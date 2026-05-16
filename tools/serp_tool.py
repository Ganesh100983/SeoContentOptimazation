"""SERP API integration – Google, News, YouTube, and Trends search."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

import requests
from loguru import logger

from config.settings import settings


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class SearchResults:
    """Structured output from all search sources."""

    topic: str
    trending_titles: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    viral_hooks: list[str] = field(default_factory=list)
    search_insights: list[str] = field(default_factory=list)
    trending_hashtags: list[str] = field(default_factory=list)
    content_opportunities: list[str] = field(default_factory=list)
    youtube_trends: list[str] = field(default_factory=list)
    competitor_headlines: list[str] = field(default_factory=list)
    recent_news: list[str] = field(default_factory=list)
    related_questions: list[str] = field(default_factory=list)
    search_intent: str = "informational"

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic": self.topic,
            "trending_titles": self.trending_titles,
            "keywords": self.keywords,
            "viral_hooks": self.viral_hooks,
            "search_insights": self.search_insights,
            "trending_hashtags": self.trending_hashtags,
            "content_opportunities": self.content_opportunities,
            "youtube_trends": self.youtube_trends,
            "competitor_headlines": self.competitor_headlines,
            "recent_news": self.recent_news,
            "related_questions": self.related_questions,
            "search_intent": self.search_intent,
        }

    def to_markdown_summary(self) -> str:
        lines = [f"# Search Intelligence: {self.topic}\n"]
        if self.trending_titles:
            lines.append("## Trending Titles\n" + "\n".join(f"- {t}" for t in self.trending_titles))
        if self.keywords:
            lines.append("\n## Top Keywords\n" + ", ".join(self.keywords))
        if self.viral_hooks:
            lines.append("\n## Viral Hooks\n" + "\n".join(f"- {h}" for h in self.viral_hooks))
        if self.youtube_trends:
            lines.append("\n## YouTube Trends\n" + "\n".join(f"- {y}" for y in self.youtube_trends))
        if self.recent_news:
            lines.append("\n## Recent News\n" + "\n".join(f"- {n}" for n in self.recent_news))
        if self.related_questions:
            lines.append("\n## People Also Ask\n" + "\n".join(f"- {q}" for q in self.related_questions))
        return "\n".join(lines)


# ── SERP Tool ─────────────────────────────────────────────────────────────────

class SerpTool:
    """Wrapper around the SerpAPI for multi-source content research."""

    BASE_URL = "https://serpapi.com/search"

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or settings.SERPAPI_API_KEY
        self._rate_limit_delay = 1.0  # seconds between requests

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _request(self, params: dict[str, Any]) -> dict[str, Any]:
        """Execute one SerpAPI request with retry logic."""
        if not self.api_key:
            logger.warning("No SERPAPI_API_KEY – returning empty results")
            return {}

        params["api_key"] = self.api_key
        last_error: Exception | None = None

        for attempt in range(settings.MAX_RETRIES):
            try:
                response = requests.get(self.BASE_URL, params=params, timeout=30)
                response.raise_for_status()
                return response.json()
            except requests.exceptions.RequestException as exc:
                last_error = exc
                wait = settings.RETRY_DELAY * (attempt + 1)
                logger.warning(f"SERP request failed (attempt {attempt + 1}): {exc}. Retrying in {wait}s")
                time.sleep(wait)

        logger.error(f"SERP request exhausted retries: {last_error}")
        return {}

    # ── Public search methods ─────────────────────────────────────────────────

    def google_search(self, query: str, num: int = 10) -> dict[str, Any]:
        """Standard Google search."""
        return self._request({
            "engine": "google",
            "q": query,
            "num": num,
            "gl": settings.SERP_COUNTRY,
            "hl": settings.SERP_LANGUAGE,
        })

    def google_news(self, query: str, num: int = 10) -> dict[str, Any]:
        """Google News search."""
        return self._request({
            "engine": "google_news",
            "q": query,
            "gl": settings.SERP_COUNTRY,
            "hl": settings.SERP_LANGUAGE,
            "num": num,
        })

    def youtube_search(self, query: str) -> dict[str, Any]:
        """YouTube search for trending videos."""
        return self._request({
            "engine": "youtube",
            "search_query": query,
        })

    def google_trends(self, query: str) -> dict[str, Any]:
        """Google Trends interest over time."""
        return self._request({
            "engine": "google_trends",
            "q": query,
            "data_type": "TIMESERIES",
        })

    def related_questions(self, query: str) -> list[str]:
        """Extract 'People Also Ask' questions from a Google search."""
        data = self.google_search(query, num=5)
        questions: list[str] = []
        for item in data.get("related_questions", []):
            q = item.get("question", "")
            if q:
                questions.append(q)
        return questions[:8]

    # ── Aggregation ───────────────────────────────────────────────────────────

    def research_topic(self, topic: str) -> SearchResults:
        """
        Aggregate search data from multiple sources into a SearchResults object.
        Falls back to mock data when no API key is configured.
        """
        if not self.api_key:
            return self._mock_results(topic)

        results = SearchResults(topic=topic)

        # ── Google Web ────────────────────────────────────────────────────────
        try:
            logger.info(f"Searching Google for: {topic}")
            web = self.google_search(topic, num=settings.SERP_NUM_RESULTS)
            time.sleep(self._rate_limit_delay)

            for item in web.get("organic_results", [])[:10]:
                title = item.get("title", "")
                snippet = item.get("snippet", "")
                if title:
                    results.competitor_headlines.append(title)
                if snippet:
                    results.search_insights.append(snippet)

            for suggestion in web.get("related_searches", [])[:8]:
                kw = suggestion.get("query", "")
                if kw:
                    results.keywords.append(kw)

            for item in web.get("related_questions", [])[:6]:
                q = item.get("question", "")
                if q:
                    results.related_questions.append(q)

            search_info = web.get("search_information", {})
            results.search_intent = self._infer_intent(topic, web)

        except Exception as exc:
            logger.error(f"Google search error: {exc}")

        # ── Google News ───────────────────────────────────────────────────────
        try:
            logger.info(f"Fetching news for: {topic}")
            news = self.google_news(topic)
            time.sleep(self._rate_limit_delay)

            for item in news.get("news_results", [])[:8]:
                headline = item.get("title", "")
                if headline:
                    results.recent_news.append(headline)

        except Exception as exc:
            logger.error(f"News search error: {exc}")

        # ── YouTube ───────────────────────────────────────────────────────────
        try:
            logger.info(f"Searching YouTube for: {topic}")
            yt = self.youtube_search(topic)
            time.sleep(self._rate_limit_delay)

            for item in yt.get("video_results", [])[:8]:
                title = item.get("title", "")
                if title:
                    results.youtube_trends.append(title)

        except Exception as exc:
            logger.error(f"YouTube search error: {exc}")

        # ── Post-process ──────────────────────────────────────────────────────
        results.trending_titles = (
            results.competitor_headlines[:5]
            + results.recent_news[:3]
            + results.youtube_trends[:2]
        )
        results.viral_hooks = self._generate_hooks(results.competitor_headlines, topic)
        results.trending_hashtags = self._generate_hashtags(topic, results.keywords)
        results.content_opportunities = self._identify_opportunities(results)

        # Deduplicate
        results.keywords = list(dict.fromkeys(results.keywords))[:15]
        results.trending_titles = list(dict.fromkeys(results.trending_titles))[:10]

        logger.info(
            f"Research complete – {len(results.keywords)} keywords, "
            f"{len(results.trending_titles)} titles, {len(results.youtube_trends)} YT trends"
        )
        return results

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _infer_intent(topic: str, web_data: dict) -> str:
        topic_lower = topic.lower()
        if any(w in topic_lower for w in ["how", "what", "why", "explain", "guide"]):
            return "informational"
        if any(w in topic_lower for w in ["buy", "best", "top", "review", "price"]):
            return "commercial"
        if any(w in topic_lower for w in ["vs", "compare", "difference"]):
            return "comparative"
        if any(w in topic_lower for w in ["download", "get", "login", "sign up"]):
            return "transactional"
        return "informational"

    @staticmethod
    def _generate_hooks(headlines: list[str], topic: str) -> list[str]:
        hooks = [
            f"Why {topic} is changing everything in 2025",
            f"The truth about {topic} nobody talks about",
            f"I tested {topic} for 30 days – here's what happened",
            f"{topic}: What experts don't want you to know",
            f"How {topic} made me rethink everything",
        ]
        for h in headlines[:3]:
            if h:
                hooks.append(h)
        return hooks[:8]

    @staticmethod
    def _generate_hashtags(topic: str, keywords: list[str]) -> list[str]:
        base = topic.replace(" ", "")
        tags = [f"#{base}", f"#{base}Tips", f"#{base}2025", "#Viral", "#Trending"]
        for kw in keywords[:5]:
            clean = kw.strip().replace(" ", "").replace("-", "")
            if clean:
                tags.append(f"#{clean}")
        return list(dict.fromkeys(tags))[:15]

    @staticmethod
    def _identify_opportunities(results: SearchResults) -> list[str]:
        opps = []
        if results.related_questions:
            opps.append(f"FAQ article answering: {results.related_questions[0]}")
        if results.youtube_trends:
            opps.append(f"YouTube video: {results.youtube_trends[0]}")
        if results.recent_news:
            opps.append(f"News commentary: {results.recent_news[0]}")
        opps += [
            f"Listicle: Top 10 {results.topic} Tips",
            f"Case study: How {results.topic} transformed a business",
            f"Comparison: {results.topic} vs alternatives",
            f"Beginner guide: {results.topic} 101",
        ]
        return opps[:8]

    @staticmethod
    def _mock_results(topic: str) -> SearchResults:
        """Return realistic mock data for demo / no-key scenarios."""
        logger.info(f"Using mock search data for topic: {topic}")
        return SearchResults(
            topic=topic,
            trending_titles=[
                f"10 Reasons {topic} Will Dominate 2025",
                f"The Ultimate Guide to {topic} for Beginners",
                f"How Experts Are Using {topic} to Grow 10x",
                f"{topic} Secrets Revealed: What the Pros Know",
                f"Why {topic} Is Going Viral Right Now",
            ],
            keywords=[
                topic,
                f"{topic} guide",
                f"best {topic}",
                f"{topic} tips",
                f"how to {topic}",
                f"{topic} 2025",
                f"{topic} tutorial",
                f"{topic} strategy",
            ],
            viral_hooks=[
                f"This {topic} trick saved me 10 hours a week",
                f"Why everyone is suddenly talking about {topic}",
                f"The {topic} method that went viral overnight",
                f"I wish I knew this about {topic} sooner",
            ],
            search_insights=[
                f"{topic} is one of the fastest-growing topics online",
                f"Search volume for {topic} has increased 300% this year",
                f"Beginners and experts alike are searching for {topic} content",
            ],
            trending_hashtags=[
                f"#{topic.replace(' ', '')}",
                f"#{topic.replace(' ', '')}Tips",
                "#Trending",
                "#Viral",
                "#ContentCreator",
                "#DigitalMarketing",
            ],
            content_opportunities=[
                f"In-depth beginner guide to {topic}",
                f"Top 10 {topic} tools for 2025",
                f"Case study: {topic} success story",
                f"FAQ: Everything about {topic}",
            ],
            youtube_trends=[
                f"{topic} Full Tutorial for Beginners",
                f"How I Used {topic} to Go Viral",
                f"{topic} Review: Is It Worth It?",
            ],
            competitor_headlines=[
                f"Complete {topic} Guide 2025",
                f"Best {topic} Strategies That Actually Work",
                f"{topic} for Beginners: Step by Step",
            ],
            recent_news=[
                f"{topic} sees record engagement in Q1 2025",
                f"Major brands doubling down on {topic}",
                f"New research reveals surprising {topic} insights",
            ],
            related_questions=[
                f"What is {topic}?",
                f"How do I get started with {topic}?",
                f"Is {topic} worth learning in 2025?",
                f"What are the best tools for {topic}?",
            ],
            search_intent="informational",
        )


# ── Module-level convenience function (used by agents as a tool) ──────────────

_tool_instance = SerpTool()


async def search_trending_content(topic: str) -> dict[str, Any]:
    """
    Search for trending and viral content about the given topic.

    Returns a structured dict with trending titles, keywords, viral hooks,
    YouTube trends, recent news, and content opportunities.
    """
    loop = asyncio.get_event_loop()
    results: SearchResults = await loop.run_in_executor(
        None, _tool_instance.research_topic, topic
    )
    return results.to_dict()
