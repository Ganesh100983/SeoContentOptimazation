"""
Main orchestration pipeline – coordinates SearchAgent → ContentWriterAgent → SeoOptimizationAgent.

Supports two execution modes:
  1. Pipeline mode (default): sequential agent execution, clean data passing
  2. GroupChat mode: AutoGen multi-agent conversation for interactive workflows
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.models.openai import OpenAIChatCompletionClient
from loguru import logger

from agents.content_writer_agent import ContentWriterAgent
from agents.search_agent import SearchAgent
from agents.seo_optimization_agent import SeoOptimizationAgent
from config.settings import settings


# ── Pipeline result ───────────────────────────────────────────────────────────

class PipelineResult:
    """Holds the complete output of one pipeline run."""

    def __init__(
        self,
        topic: str,
        search_data: dict[str, Any],
        content_data: dict[str, Any],
        seo_report: dict[str, Any],
        elapsed_seconds: float,
    ) -> None:
        self.topic = topic
        self.search_data = search_data
        self.content_data = content_data
        self.seo_report = seo_report
        self.elapsed_seconds = elapsed_seconds
        self.timestamp = datetime.now().isoformat()

    @property
    def final_content(self) -> str:
        return self.content_data.get("content", "")

    @property
    def seo_score(self) -> int:
        return self.seo_report.get("overall_score", 0)

    @property
    def meta_title(self) -> str:
        return self.seo_report.get("meta_title", "")

    @property
    def meta_description(self) -> str:
        return self.seo_report.get("meta_description", "")

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic": self.topic,
            "timestamp": self.timestamp,
            "elapsed_seconds": self.elapsed_seconds,
            "search_data": self.search_data,
            "content_data": self.content_data,
            "seo_report": self.seo_report,
        }

    def save(self, output_dir: Path | None = None) -> Path:
        """Save result to outputs/ directory as JSON + Markdown."""
        out_dir = output_dir or settings.OUTPUTS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)

        safe_topic = "".join(c if c.isalnum() or c in " -_" else "_" for c in self.topic)[:50]
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"{safe_topic}_{ts}"

        # Save JSON (full result)
        json_path = out_dir / f"{base_name}.json"
        json_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Save Markdown (final content + meta)
        md_path = out_dir / f"{base_name}.md"
        md_content = self._build_markdown_output()
        md_path.write_text(md_content, encoding="utf-8")

        logger.info(f"Results saved: {json_path} | {md_path}")
        return md_path

    def _build_markdown_output(self) -> str:
        seo = self.seo_report
        return f"""---
title: "{seo.get('meta_title', self.topic)}"
description: "{seo.get('meta_description', '')}"
focus_keyword: "{seo.get('focus_keyword', self.topic)}"
seo_score: {self.seo_score}
word_count: {seo.get('word_count', 0)}
generated_at: {self.timestamp}
---

{self.final_content}

---
## SEO Metadata

**Meta Title:** {self.meta_title}
**Meta Description:** {self.meta_description}
**SEO Score:** {self.seo_score}/100

### Suggested Tags
{', '.join(seo.get('suggested_tags', []))}

### Improvement Suggestions
{chr(10).join('- ' + i for i in seo.get('improvements', []))}
"""


# ── Main pipeline ─────────────────────────────────────────────────────────────

class ContentPipeline:
    """
    Orchestrates the three-agent pipeline:
      SearchAgent → ContentWriterAgent → SeoOptimizationAgent
    """

    def __init__(self) -> None:
        settings.validate()
        settings.ensure_output_dir()
        self.search_agent = SearchAgent()
        self.content_writer = ContentWriterAgent()
        self.seo_optimizer = SeoOptimizationAgent()

    async def run(
        self,
        topic: str,
        content_type: str = "blog_article",
        language: str = "English",
        additional_instructions: str = "",
        progress_callback: Callable[[str, int], None] | None = None,
        generate_extras: bool = False,
    ) -> PipelineResult:
        """
        Execute the full pipeline for a given topic.

        Args:
            topic: The content topic / seed keyword
            content_type: One of the supported content types
            language: Output language for the content
            additional_instructions: Extra guidance for the writer
            progress_callback: Optional (message, percent) callback for UI updates
            generate_extras: Whether to generate YouTube titles, thumbnails, image prompts

        Returns:
            PipelineResult with all outputs
        """
        start = time.time()
        _progress = progress_callback or (lambda msg, pct: logger.info(f"[{pct}%] {msg}"))

        # ── Stage 1: Research ─────────────────────────────────────────────────
        _progress("Researching trending content...", 10)
        search_data = await self.search_agent.research(topic)

        # ── Stage 2: Write content ─────────────────────────────────────────────
        _progress(f"Writing {content_type.replace('_', ' ')}...", 40)
        content_data = await self.content_writer.generate(
            topic=topic,
            search_data=search_data,
            content_type=content_type,
            language=language,
            additional_instructions=additional_instructions,
        )

        # ── Stage 3: SEO optimisation ─────────────────────────────────────────
        _progress("Optimising for SEO...", 70)
        seo_report = await self.seo_optimizer.optimize(
            content_data=content_data,
            search_data=search_data,
        )

        # ── Extras (optional) ─────────────────────────────────────────────────
        if generate_extras:
            _progress("Generating bonus assets...", 85)
            try:
                yt_titles = await self.content_writer.generate_youtube_titles(
                    topic, search_data, count=10
                )
                seo_report["youtube_titles"] = yt_titles

                thumbnail = await self.content_writer.generate_thumbnail_text(
                    content_data.get("title", topic), topic
                )
                seo_report["thumbnail_text"] = thumbnail

                img_prompts = await self.content_writer.generate_image_prompts(
                    topic, content_data.get("content", ""), count=5
                )
                seo_report["image_prompts"] = img_prompts
            except Exception as exc:
                logger.warning(f"Extras generation failed: {exc}")

        elapsed = round(time.time() - start, 2)
        _progress("Pipeline complete!", 100)
        logger.info(f"Pipeline finished in {elapsed}s | SEO score: {seo_report.get('overall_score', 0)}/100")

        return PipelineResult(
            topic=topic,
            search_data=search_data,
            content_data=content_data,
            seo_report=seo_report,
            elapsed_seconds=elapsed,
        )

    def run_sync(
        self,
        topic: str,
        content_type: str = "blog_article",
        language: str = "English",
        additional_instructions: str = "",
        progress_callback: Callable[[str, int], None] | None = None,
        generate_extras: bool = False,
    ) -> PipelineResult:
        """Synchronous wrapper for use in non-async contexts (e.g. Streamlit)."""
        return asyncio.run(
            self.run(
                topic=topic,
                content_type=content_type,
                language=language,
                additional_instructions=additional_instructions,
                progress_callback=progress_callback,
                generate_extras=generate_extras,
            )
        )


# ── GroupChat mode ────────────────────────────────────────────────────────────

async def run_group_chat(topic: str, content_type: str = "blog_article") -> str:
    """
    Run the three agents as an AutoGen GroupChat for interactive orchestration.

    Returns the final combined output as a string.
    """
    if not settings.OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is required")

    model_client = OpenAIChatCompletionClient(
        model=settings.MODEL_NAME,
        api_key=settings.OPENAI_API_KEY,
        temperature=0.7,
    )

    from tools.serp_tool import search_trending_content

    search_agent = AssistantAgent(
        name="SearchAgent",
        model_client=model_client,
        tools=[search_trending_content],
        reflect_on_tool_use=True,
        system_message=(
            "You are a viral content research specialist. "
            "Search for trending content about the given topic using your tools. "
            "Return a comprehensive JSON with trending titles, keywords, viral hooks, "
            "YouTube trends, and content opportunities. "
            "End your response with 'SEARCH_COMPLETE'."
        ),
    )

    writer_agent = AssistantAgent(
        name="ContentWriterAgent",
        model_client=model_client,
        system_message=(
            f"You are an elite content writer specialising in {content_type.replace('_', ' ')}. "
            "Take the search research from SearchAgent and write high-quality, SEO-friendly content. "
            "Use viral hooks, compelling headlines, and clear structure. "
            "End your response with 'WRITING_COMPLETE'."
        ),
    )

    seo_agent = AssistantAgent(
        name="SeoOptimizationAgent",
        model_client=model_client,
        system_message=(
            "You are an SEO expert. "
            "Optimise the content from ContentWriterAgent. "
            "Provide: meta title, meta description, SEO score (0-100), keyword recommendations, "
            "and the final optimised content. "
            "End your response with 'TERMINATE'."
        ),
    )

    termination = TextMentionTermination("TERMINATE") | MaxMessageTermination(
        settings.MAX_ROUNDS
    )
    team = RoundRobinGroupChat(
        participants=[search_agent, writer_agent, seo_agent],
        termination_condition=termination,
    )

    task = (
        f"Create a {content_type.replace('_', ' ')} about: '{topic}'. "
        "Follow the pipeline: 1) SearchAgent researches first, "
        "2) ContentWriterAgent writes the content, "
        "3) SeoOptimizationAgent optimises and provides the final output."
    )

    logger.info(f"[GroupChat] Starting for topic: '{topic}'")
    from autogen_agentchat.ui import Console

    result = await Console(team.run_stream(task=task))

    output_parts = []
    for msg in result.messages:
        if hasattr(msg, "content") and isinstance(msg.content, str):
            output_parts.append(f"**{msg.source}:**\n{msg.content}\n")

    return "\n---\n".join(output_parts)


# ── CLI entry point ───────────────────────────────────────────────────────────

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Viral Content Generator CLI")
    parser.add_argument("topic", help="Content topic / seed keyword")
    parser.add_argument(
        "--type",
        default="blog_article",
        choices=settings.SUPPORTED_CONTENT_TYPES,
        help="Content type to generate",
    )
    parser.add_argument("--language", default="English", help="Output language")
    parser.add_argument("--extras", action="store_true", help="Generate bonus assets")
    parser.add_argument("--groupchat", action="store_true", help="Use GroupChat mode")
    parser.add_argument("--save", action="store_true", help="Save output to outputs/")

    args = parser.parse_args()

    if not settings.validate():
        print("ERROR: Required API keys are missing. Check your .env file.")
        return

    if args.groupchat:
        print(f"\n[GroupChat Mode] Generating {args.type} about: {args.topic}\n")
        output = asyncio.run(run_group_chat(args.topic, args.type))
        print(output)
        return

    print(f"\n[Pipeline Mode] Generating {args.type} about: {args.topic}\n")
    pipeline = ContentPipeline()

    def progress(msg: str, pct: int) -> None:
        bar = "=" * (pct // 5) + " " * (20 - pct // 5)
        print(f"\r[{bar}] {pct:3d}%  {msg}", end="", flush=True)

    result = pipeline.run_sync(
        topic=args.topic,
        content_type=args.type,
        language=args.language,
        progress_callback=progress,
        generate_extras=args.extras,
    )

    print(f"\n\nSEO Score: {result.seo_score}/100")
    print(f"Word Count: {result.content_data.get('word_count', 0)}")
    print(f"Meta Title: {result.meta_title}")
    print(f"Meta Description: {result.meta_description}")
    print("\n" + "=" * 60)
    print(result.final_content[:2000] + ("..." if len(result.final_content) > 2000 else ""))

    if args.save:
        path = result.save()
        print(f"\nSaved to: {path}")


if __name__ == "__main__":
    main()
