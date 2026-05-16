"""SearchAgent – discovers trending and viral content using SERP API + LLM analysis."""

from __future__ import annotations

import json
from typing import Any

from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from loguru import logger

from config.settings import settings
from tools.serp_tool import SerpTool, SearchResults, search_trending_content


SYSTEM_MESSAGE = """You are an expert content research analyst and viral trend strategist.

Your job is to analyse raw search data and extract the most valuable content intelligence.

When given search data about a topic, you MUST:
1. Identify the top trending keywords and phrases (with search intent context)
2. Extract or craft compelling viral hooks that make people WANT to click
3. Spot content gaps that competitors haven't covered well
4. Surface the most engaging YouTube video angles
5. Recommend the best content opportunities for maximum reach
6. Identify trending hashtags for social amplification
7. Summarise user search intent

Always respond with a well-structured JSON object following this exact schema:
{
  "topic": "<original topic>",
  "trending_titles": ["<title1>", ...],
  "keywords": ["<keyword1>", ...],
  "viral_hooks": ["<hook1>", ...],
  "search_insights": ["<insight1>", ...],
  "trending_hashtags": ["#tag1", ...],
  "content_opportunities": ["<opportunity1>", ...],
  "youtube_trends": ["<yt_title1>", ...],
  "competitor_headlines": ["<headline1>", ...],
  "recent_news": ["<news1>", ...],
  "related_questions": ["<question1>", ...],
  "search_intent": "<informational|commercial|transactional|comparative>",
  "analysis_summary": "<2-3 sentence strategic summary>"
}

Be data-driven, creative, and commercially minded. Think like a top content strategist.
"""


class SearchAgent:
    """
    Wraps an AutoGen AssistantAgent to research trending content.

    Uses SerpTool to fetch live search data, then uses an LLM to
    enrich and structure the findings into actionable content intelligence.
    """

    def __init__(self) -> None:
        self._model_client = OpenAIChatCompletionClient(
            model=settings.MODEL_NAME,
            api_key=settings.OPENAI_API_KEY,
            temperature=0.3,  # lower temp for factual research
        )
        self._serp = SerpTool()
        self._agent = AssistantAgent(
            name="SearchAgent",
            model_client=self._model_client,
            tools=[search_trending_content],
            system_message=SYSTEM_MESSAGE,
            reflect_on_tool_use=True,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    async def research(self, topic: str) -> dict[str, Any]:
        """
        Research a topic and return structured content intelligence.

        Steps:
        1. Fetch raw data via SerpTool (live search or mock)
        2. Send raw data + topic to the LLM for enrichment
        3. Parse and return the structured JSON result
        """
        logger.info(f"[SearchAgent] Starting research for: '{topic}'")

        # Step 1: Gather raw search data
        raw: SearchResults = await self._fetch_raw(topic)

        # Step 2: LLM enrichment
        enriched = await self._enrich_with_llm(topic, raw)

        logger.info(f"[SearchAgent] Research complete for: '{topic}'")
        return enriched

    # ── Private helpers ───────────────────────────────────────────────────────

    async def _fetch_raw(self, topic: str) -> SearchResults:
        """Fetch raw data from SERP API."""
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._serp.research_topic, topic)

    async def _enrich_with_llm(self, topic: str, raw: SearchResults) -> dict[str, Any]:
        """Send raw search data to LLM for strategic analysis."""
        prompt = f"""Analyse the following search data for the topic: "{topic}"

Raw Search Data:
{json.dumps(raw.to_dict(), indent=2)}

Based on this data, provide your enriched content intelligence JSON.
Focus on maximising viral potential and SEO value.
Ensure all arrays have at least 5 items each.
Return ONLY valid JSON, no markdown fences."""

        try:
            result = await self._agent.run(task=prompt)
            response_text = self._extract_last_message(result)
            parsed = self._parse_json_response(response_text, raw)
            return parsed
        except Exception as exc:
            logger.warning(f"[SearchAgent] LLM enrichment failed ({exc}), using raw data")
            return raw.to_dict()

    @staticmethod
    def _extract_last_message(result: Any) -> str:
        """Extract text content from the last agent message."""
        if hasattr(result, "messages") and result.messages:
            last = result.messages[-1]
            if hasattr(last, "content"):
                content = last.content
                if isinstance(content, list):
                    return " ".join(
                        part.text if hasattr(part, "text") else str(part)
                        for part in content
                    )
                return str(content)
        return ""

    @staticmethod
    def _parse_json_response(text: str, fallback: SearchResults) -> dict[str, Any]:
        """Parse JSON from LLM response with graceful fallback."""
        # Strip markdown fences if present
        clean = text.strip()
        if clean.startswith("```"):
            lines = clean.split("\n")
            clean = "\n".join(lines[1:-1]) if len(lines) > 2 else clean

        try:
            parsed = json.loads(clean)
            # Ensure required fields exist
            base = fallback.to_dict()
            base.update(parsed)
            return base
        except json.JSONDecodeError:
            logger.warning("[SearchAgent] Could not parse JSON response, using fallback")
            return fallback.to_dict()
