"""ContentWriterAgent – generates high-quality, SEO-friendly content from research data."""

from __future__ import annotations

import json
from typing import Any

from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from loguru import logger

from config.settings import settings


# ── Content type prompts ──────────────────────────────────────────────────────

CONTENT_PROMPTS: dict[str, str] = {
    "blog_article": """Write a comprehensive, SEO-optimised blog article.

Structure:
- Compelling H1 title (include primary keyword)
- Hook paragraph (first 150 chars must grab attention)
- Table of contents
- 5-7 H2 sections with H3 sub-sections where needed
- Each section: 150-250 words, short paragraphs (2-3 sentences), bullet points
- Include real-world examples, statistics, and actionable tips
- CTA section at the end
- FAQ section (5 questions from 'People Also Ask')
- Conclusion with strong CTA

Tone: Authoritative yet conversational. Human, not robotic.
Length: 1500-2500 words.""",

    "youtube_script": """Write an engaging YouTube video script.

Structure:
- HOOK (0-15 seconds): Bold statement or question that stops scrolling
- INTRO (15-45 seconds): Who you are, what they'll learn, subscribe reminder
- MAIN CONTENT (3-8 minutes): 4-6 sections with clear transitions
  * Each section has a key point + example + takeaway
- PATTERN INTERRUPTS: Add [PAUSE], [B-ROLL CUE], [GRAPHICS] markers
- MID-ROLL CTA (around 40% mark): Like, subscribe, comment prompt
- OUTRO (30-60 seconds): Summary, call to action, next video teaser

Tone: Conversational, energetic, like talking to a friend.
Format: Include timestamps, speaker notes in [brackets].""",

    "linkedin_post": """Write a high-engagement LinkedIn post.

Structure:
- Opening line that stops the scroll (no fluff, max 150 chars before 'see more')
- 3-5 short paragraphs with line breaks for white space
- A personal story or insight
- 3-5 concrete takeaways as a numbered list or bullets
- Thought-provoking question to drive comments
- 5-7 relevant hashtags at the end

Tone: Professional, insightful, slightly personal.
Length: 400-700 words.""",

    "twitter_thread": """Write a viral Twitter/X thread.

Structure:
- Tweet 1 (HOOK): Bold claim or surprising fact. End with "Thread 🧵"
- Tweets 2-4: Build the context and setup
- Tweets 5-8: Main insights, one per tweet, numbered
- Tweet 9-10: The big takeaway or counterintuitive insight
- Final tweet: CTA – follow, retweet, or question

Rules:
- Each tweet max 280 characters
- Use line breaks within tweets for readability
- Include 1-2 relevant emojis per tweet (not excessive)
- Number format: 1/ 2/ 3/ etc.
- End each tweet so it can stand alone but makes you want the next""",

    "instagram_caption": """Write a compelling Instagram caption.

Structure:
- First line (HOOK): Powerful single sentence before 'more' cut-off
- Body: Story or value-packed content in short paragraphs
- Emotional connection point
- Clear CTA (comment, save, share, link in bio)
- Line break separator
- 20-30 hashtags (mix of niche, medium, and broad)
  * Format: group of 5-7 niche, 5-7 medium, 5-10 broad

Tone: Authentic, relatable, inspiring.
Length: 150-300 words (body) + hashtags.""",
}

SYSTEM_MESSAGE = """You are an elite content creator and copywriter who has generated millions of viral views.

You write content that:
- Hooks readers in the first sentence
- Uses the PAS framework (Problem, Agitate, Solve)
- Tells stories that resonate emotionally
- Includes specific numbers and data points
- Has crystal-clear structure with great headings
- Drives action through strategic CTAs
- Ranks on search engines naturally
- Goes viral on social media

When writing, always:
1. Lead with the most compelling angle
2. Use power words and emotional triggers
3. Include the primary keywords naturally (not stuffed)
4. Write short, punchy sentences
5. Use active voice
6. Add value in every paragraph

Never write generic, fluffy content. Every line must earn its place."""


class ContentWriterAgent:
    """
    Generates high-quality content in multiple formats using AutoGen + OpenAI.

    Consumes search intelligence from SearchAgent and produces fully
    formatted, platform-optimised content ready for publishing.
    """

    def __init__(self) -> None:
        self._model_client = OpenAIChatCompletionClient(
            model=settings.MODEL_NAME,
            api_key=settings.OPENAI_API_KEY,
            temperature=settings.TEMPERATURE,
        )
        self._agent = AssistantAgent(
            name="ContentWriterAgent",
            model_client=self._model_client,
            system_message=SYSTEM_MESSAGE,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    async def generate(
        self,
        topic: str,
        search_data: dict[str, Any],
        content_type: str = "blog_article",
        language: str = "English",
        additional_instructions: str = "",
    ) -> dict[str, Any]:
        """
        Generate content based on research data.

        Returns a dict with:
          - content: full markdown text
          - title: extracted or generated title
          - content_type: the requested type
          - word_count: approximate word count
          - language: output language
        """
        logger.info(f"[ContentWriterAgent] Generating {content_type} for: '{topic}'")

        content_prompt = CONTENT_PROMPTS.get(content_type, CONTENT_PROMPTS["blog_article"])
        prompt = self._build_prompt(topic, search_data, content_prompt, language, additional_instructions)

        try:
            result = await self._agent.run(task=prompt)
            content = self._extract_last_message(result)
            title = self._extract_title(content, topic)
            word_count = len(content.split())

            logger.info(f"[ContentWriterAgent] Generated {word_count} words for '{topic}'")
            return {
                "content": content,
                "title": title,
                "content_type": content_type,
                "word_count": word_count,
                "language": language,
                "topic": topic,
            }
        except Exception as exc:
            logger.error(f"[ContentWriterAgent] Generation failed: {exc}")
            raise

    async def generate_youtube_titles(
        self, topic: str, search_data: dict[str, Any], count: int = 10
    ) -> list[str]:
        """Generate click-worthy YouTube video titles."""
        keywords = ", ".join(search_data.get("keywords", [])[:10])
        hooks = "\n".join(f"- {h}" for h in search_data.get("viral_hooks", [])[:5])

        prompt = f"""Generate {count} viral YouTube video titles for the topic: "{topic}"

Keywords to include: {keywords}
Viral hooks for inspiration:
{hooks}

Requirements:
- Each title must be under 70 characters
- Use numbers (e.g., "5 Ways"), questions, or power words
- Mix click-bait angles with genuine value
- Optimise for both CTR and SEO
- Vary the formats: How-to, List, Question, Story

Return ONLY a JSON array of strings, e.g.: ["Title 1", "Title 2"]"""

        result = await self._agent.run(task=prompt)
        text = self._extract_last_message(result)
        try:
            clean = text.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            return json.loads(clean)
        except Exception:
            lines = [l.strip("- •0123456789.") .strip() for l in text.split("\n") if l.strip()]
            return [l for l in lines if l][:count]

    async def generate_thumbnail_text(
        self, title: str, topic: str
    ) -> dict[str, str]:
        """Generate thumbnail text overlays for a YouTube video."""
        prompt = f"""Generate YouTube thumbnail text for this video:
Title: "{title}"
Topic: {topic}

Provide:
1. Main text (2-4 words, BIG impact)
2. Sub text (3-6 words, supporting detail)
3. Accent word (1-2 words for a badge/sticker, e.g., "FREE", "SECRET", "NEW")
4. Colour suggestion (one primary colour that fits the topic mood)

Return as JSON:
{{"main_text": "...", "sub_text": "...", "accent": "...", "colour": "..."}}"""

        result = await self._agent.run(task=prompt)
        text = self._extract_last_message(result)
        try:
            clean = text.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            return json.loads(clean)
        except Exception:
            return {
                "main_text": topic.upper()[:20],
                "sub_text": title[:40],
                "accent": "NEW",
                "colour": "#FF4444",
            }

    async def generate_image_prompts(
        self, topic: str, content: str, count: int = 5
    ) -> list[str]:
        """Generate AI image prompts for article illustrations."""
        snippet = content[:800] if len(content) > 800 else content
        prompt = f"""Create {count} detailed AI image generation prompts for a {topic} article.

Content preview:
{snippet}

Each prompt should:
- Be 30-60 words long
- Specify art style (photorealistic, illustration, 3D render, etc.)
- Include lighting, mood, and composition details
- Be safe-for-work and professional
- Be diverse in style and angle

Return ONLY a JSON array of prompt strings."""

        result = await self._agent.run(task=prompt)
        text = self._extract_last_message(result)
        try:
            clean = text.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            return json.loads(clean)
        except Exception:
            lines = [l.strip() for l in text.split("\n") if len(l.strip()) > 20]
            return lines[:count]

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _build_prompt(
        topic: str,
        search_data: dict[str, Any],
        content_prompt: str,
        language: str,
        extra: str,
    ) -> str:
        keywords = ", ".join(search_data.get("keywords", [])[:10])
        hooks = "\n".join(f"- {h}" for h in search_data.get("viral_hooks", [])[:5])
        questions = "\n".join(f"- {q}" for q in search_data.get("related_questions", [])[:5])
        news = "\n".join(f"- {n}" for n in search_data.get("recent_news", [])[:4])
        intent = search_data.get("search_intent", "informational")
        summary = search_data.get("analysis_summary", "")

        extra_block = f"\nAdditional instructions: {extra}" if extra else ""

        return f"""Create content for topic: "{topic}"
Output language: {language}
Search intent: {intent}

=== CONTENT TYPE REQUIREMENTS ===
{content_prompt}

=== SEO CONTEXT ===
Primary keyword: {topic}
Secondary keywords: {keywords}

=== VIRAL HOOKS (use the best ones) ===
{hooks}

=== PEOPLE ALSO ASK (include in FAQ if applicable) ===
{questions}

=== RECENT NEWS (add freshness/relevance) ===
{news}

=== STRATEGIC CONTEXT ===
{summary}
{extra_block}

Write the complete content now. Format in Markdown. Make it exceptional."""

    @staticmethod
    def _extract_last_message(result: Any) -> str:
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
    def _extract_title(content: str, fallback: str) -> str:
        for line in content.split("\n"):
            stripped = line.strip()
            if stripped.startswith("# "):
                return stripped[2:].strip()
        return fallback
