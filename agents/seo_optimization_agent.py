"""SeoOptimizationAgent – analyses and optimises content for maximum search visibility."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from loguru import logger

from config.settings import settings


SYSTEM_MESSAGE = """You are a world-class SEO specialist and content strategist with 15+ years of experience.

You deeply understand:
- Google's E-E-A-T framework (Experience, Expertise, Authoritativeness, Trustworthiness)
- Core Web Vitals and user experience signals
- Semantic SEO and topical authority
- Keyword density and natural language processing
- Schema markup and structured data
- Voice search and featured snippet optimisation
- Readability scores and engagement metrics

Your SEO recommendations are always:
- Specific and actionable
- Prioritised by impact
- Based on current best practices (not outdated tactics)
- Focused on user value FIRST, then technical optimisation

Always respond with valid JSON following the schema provided."""


@dataclass
class SeoReport:
    """Complete SEO analysis report."""

    # Scores (0–100)
    overall_score: int = 0
    keyword_score: int = 0
    readability_score: int = 0
    structure_score: int = 0
    engagement_score: int = 0

    # Meta
    meta_title: str = ""
    meta_description: str = ""
    focus_keyword: str = ""

    # Content
    optimized_content: str = ""
    word_count: int = 0
    keyword_density: float = 0.0
    reading_time_minutes: int = 0

    # Recommendations
    improvements: list[str] = field(default_factory=list)
    suggested_keywords: list[str] = field(default_factory=list)
    suggested_tags: list[str] = field(default_factory=list)
    faq_schema: list[dict] = field(default_factory=list)
    alt_text_suggestions: list[str] = field(default_factory=list)
    internal_link_suggestions: list[str] = field(default_factory=list)

    # Score breakdown
    score_breakdown: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_score": self.overall_score,
            "keyword_score": self.keyword_score,
            "readability_score": self.readability_score,
            "structure_score": self.structure_score,
            "engagement_score": self.engagement_score,
            "meta_title": self.meta_title,
            "meta_description": self.meta_description,
            "focus_keyword": self.focus_keyword,
            "optimized_content": self.optimized_content,
            "word_count": self.word_count,
            "keyword_density": self.keyword_density,
            "reading_time_minutes": self.reading_time_minutes,
            "improvements": self.improvements,
            "suggested_keywords": self.suggested_keywords,
            "suggested_tags": self.suggested_tags,
            "faq_schema": self.faq_schema,
            "alt_text_suggestions": self.alt_text_suggestions,
            "internal_link_suggestions": self.internal_link_suggestions,
            "score_breakdown": self.score_breakdown,
        }

    def grade(self) -> str:
        score = self.overall_score
        if score >= 90:
            return "A+"
        if score >= 80:
            return "A"
        if score >= 70:
            return "B"
        if score >= 60:
            return "C"
        return "D"


class SeoOptimizationAgent:
    """
    Combines algorithmic SEO analysis with LLM-powered optimisation.

    Algorithmic checks (fast, deterministic):
    - Keyword density calculation
    - Heading structure validation
    - Word count and reading time
    - Sentence length analysis

    LLM-powered enhancements:
    - Meta title / description generation
    - Semantic keyword suggestions
    - Content optimisation rewrites
    - FAQ schema generation
    - ALT text suggestions
    """

    WORDS_PER_MINUTE = 238  # average adult reading speed

    def __init__(self) -> None:
        self._model_client = OpenAIChatCompletionClient(
            model=settings.MODEL_NAME,
            api_key=settings.OPENAI_API_KEY,
            temperature=0.4,
        )
        self._agent = AssistantAgent(
            name="SeoOptimizationAgent",
            model_client=self._model_client,
            system_message=SYSTEM_MESSAGE,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    async def optimize(
        self,
        content_data: dict[str, Any],
        search_data: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Full SEO pipeline: analyse → LLM optimise → generate report.

        Returns the complete SeoReport as a dict.
        """
        content = content_data.get("content", "")
        topic = content_data.get("topic", "")
        focus_kw = topic

        logger.info(f"[SeoOptimizationAgent] Analysing content for: '{topic}'")

        # Step 1: Algorithmic analysis
        report = self._algorithmic_analysis(content, focus_kw)

        # Step 2: LLM enrichment (meta, improvements, FAQ)
        llm_additions = await self._llm_optimization(content, topic, search_data, report)
        self._merge_llm_results(report, llm_additions)

        # Step 3: Compute final score
        report.overall_score = self._compute_overall_score(report)

        logger.info(
            f"[SeoOptimizationAgent] SEO score: {report.overall_score}/100 "
            f"({report.grade()}) for '{topic}'"
        )
        return report.to_dict()

    # ── Algorithmic analysis ──────────────────────────────────────────────────

    def _algorithmic_analysis(self, content: str, keyword: str) -> SeoReport:
        report = SeoReport()
        report.focus_keyword = keyword
        report.optimized_content = content

        words = content.split()
        report.word_count = len(words)
        report.reading_time_minutes = max(1, round(report.word_count / self.WORDS_PER_MINUTE))

        # Keyword density
        kw_count = self._count_keyword_occurrences(content, keyword)
        report.keyword_density = round((kw_count / max(report.word_count, 1)) * 100, 2)

        # Heading structure
        h1_count = len(re.findall(r"^# .+", content, re.MULTILINE))
        h2_count = len(re.findall(r"^## .+", content, re.MULTILINE))
        h3_count = len(re.findall(r"^### .+", content, re.MULTILINE))

        # Sentence analysis
        sentences = re.split(r"[.!?]+", content)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
        avg_sentence_length = (
            sum(len(s.split()) for s in sentences) / len(sentences)
            if sentences else 0
        )

        # Paragraph analysis
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
        avg_para_length = (
            sum(len(p.split()) for p in paragraphs) / len(paragraphs)
            if paragraphs else 0
        )

        # ── Keyword score ──────────────────────────────────────────────────────
        kd = report.keyword_density
        if 0.5 <= kd <= 2.5:
            report.keyword_score = 90
        elif 0.3 <= kd < 0.5 or 2.5 < kd <= 3.5:
            report.keyword_score = 70
        elif kd > 3.5:
            report.keyword_score = 40
        else:
            report.keyword_score = 30

        # ── Structure score ────────────────────────────────────────────────────
        structure_points = 0
        if h1_count == 1:
            structure_points += 30
        elif h1_count > 1:
            structure_points += 15
        if h2_count >= 3:
            structure_points += 30
        elif h2_count >= 1:
            structure_points += 20
        if h3_count >= 2:
            structure_points += 20
        if report.word_count >= 1000:
            structure_points += 20
        report.structure_score = min(100, structure_points)

        # ── Readability score ──────────────────────────────────────────────────
        readability_points = 100
        if avg_sentence_length > 25:
            readability_points -= 20
        elif avg_sentence_length > 20:
            readability_points -= 10
        if avg_para_length > 150:
            readability_points -= 15
        has_bullets = bool(re.search(r"^[-*•]\s", content, re.MULTILINE))
        has_numbered = bool(re.search(r"^\d+\.\s", content, re.MULTILINE))
        if not (has_bullets or has_numbered):
            readability_points -= 15
        report.readability_score = max(0, readability_points)

        # ── Engagement score ───────────────────────────────────────────────────
        engagement_points = 0
        if re.search(r"\?", content):
            engagement_points += 20
        power_words = ["secret", "proven", "ultimate", "free", "discover",
                       "instantly", "guaranteed", "exclusive", "best", "top"]
        found_power = sum(1 for pw in power_words if pw in content.lower())
        engagement_points += min(30, found_power * 10)
        if re.search(r"(cta|call to action|click here|learn more|get started|"
                     r"subscribe|download|sign up)", content, re.IGNORECASE):
            engagement_points += 25
        if report.word_count >= 1500:
            engagement_points += 25
        report.engagement_score = min(100, engagement_points)

        # ── Score breakdown metadata ───────────────────────────────────────────
        report.score_breakdown = {
            "keyword_density_pct": report.keyword_density,
            "word_count": report.word_count,
            "reading_time_min": report.reading_time_minutes,
            "h1_count": h1_count,
            "h2_count": h2_count,
            "h3_count": h3_count,
            "avg_sentence_words": round(avg_sentence_length, 1),
            "avg_paragraph_words": round(avg_para_length, 1),
            "has_bullet_points": has_bullets,
            "has_numbered_lists": has_numbered,
            "keyword_occurrences": kw_count,
        }

        return report

    # ── LLM optimisation ──────────────────────────────────────────────────────

    async def _llm_optimization(
        self,
        content: str,
        topic: str,
        search_data: dict[str, Any],
        report: SeoReport,
    ) -> dict[str, Any]:
        keywords = ", ".join(search_data.get("keywords", [])[:12])
        questions = search_data.get("related_questions", [])[:5]
        kd = report.keyword_density
        word_count = report.word_count

        issues = []
        if kd < 0.5:
            issues.append(f"Keyword density is only {kd}% – increase natural mentions of '{topic}'")
        if kd > 3.0:
            issues.append(f"Keyword density {kd}% is too high – reduce to 1–2%")
        if word_count < 1000:
            issues.append(f"Content is only {word_count} words – expand to at least 1200 for SEO")
        if report.structure_score < 70:
            issues.append("Add more H2/H3 subheadings for better content structure")
        if report.readability_score < 70:
            issues.append("Shorten sentences and break up long paragraphs")

        issues_text = "\n".join(f"- {i}" for i in issues) if issues else "- Content looks well-structured"
        faq_text = "\n".join(f"- {q}" for q in questions)

        prompt = f"""Perform SEO optimisation analysis for this content about "{topic}".

Current metrics:
- Word count: {word_count}
- Keyword density: {kd}%
- Structure score: {report.structure_score}/100
- Readability score: {report.readability_score}/100

Known issues:
{issues_text}

Available keywords: {keywords}

FAQ questions to use:
{faq_text}

Provide a complete SEO optimisation package. Return ONLY valid JSON with this exact structure:
{{
  "meta_title": "<55-60 char SEO title including primary keyword>",
  "meta_description": "<150-160 char description with keyword and clear CTA>",
  "improvements": ["<specific actionable improvement 1>", "<improvement 2>", ...],
  "suggested_keywords": ["<semantic keyword 1>", "<keyword 2>", ...],
  "suggested_tags": ["<tag1>", "<tag2>", ...],
  "faq_schema": [
    {{"question": "<q>", "answer": "<concise answer>"}},
    ...
  ],
  "alt_text_suggestions": ["<Alt text for image 1>", "..."],
  "internal_link_suggestions": ["<Suggested internal link anchor text and target topic>", "..."],
  "content_improvements": "<2-3 paragraphs of specific, prioritised recommendations>"
}}

Be specific. Reference actual content where possible. Prioritise by SEO impact."""

        try:
            result = await self._agent.run(task=prompt)
            text = self._extract_last_message(result)
            return self._parse_llm_json(text)
        except Exception as exc:
            logger.warning(f"[SeoOptimizationAgent] LLM optimisation failed: {exc}")
            return self._fallback_seo(topic, report)

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _count_keyword_occurrences(text: str, keyword: str) -> int:
        return len(re.findall(re.escape(keyword.lower()), text.lower()))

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
    def _parse_llm_json(text: str) -> dict[str, Any]:
        clean = text.strip()
        if clean.startswith("```"):
            lines = clean.split("\n")
            clean = "\n".join(lines[1:-1]) if len(lines) > 2 else clean
        try:
            return json.loads(clean)
        except json.JSONDecodeError:
            # Try to extract JSON object
            match = re.search(r"\{[\s\S]+\}", clean)
            if match:
                try:
                    return json.loads(match.group())
                except Exception:
                    pass
        return {}

    @staticmethod
    def _merge_llm_results(report: SeoReport, llm: dict[str, Any]) -> None:
        if llm.get("meta_title"):
            report.meta_title = llm["meta_title"]
        if llm.get("meta_description"):
            report.meta_description = llm["meta_description"]
        report.improvements = llm.get("improvements", [])
        report.suggested_keywords = llm.get("suggested_keywords", [])
        report.suggested_tags = llm.get("suggested_tags", [])
        report.faq_schema = llm.get("faq_schema", [])
        report.alt_text_suggestions = llm.get("alt_text_suggestions", [])
        report.internal_link_suggestions = llm.get("internal_link_suggestions", [])

    @staticmethod
    def _compute_overall_score(report: SeoReport) -> int:
        weights = {
            "keyword": 0.25,
            "structure": 0.30,
            "readability": 0.25,
            "engagement": 0.20,
        }
        score = (
            report.keyword_score * weights["keyword"]
            + report.structure_score * weights["structure"]
            + report.readability_score * weights["readability"]
            + report.engagement_score * weights["engagement"]
        )
        # Bonus: meta data present
        if report.meta_title and report.meta_description:
            score = min(100, score + 5)
        return round(score)

    @staticmethod
    def _fallback_seo(topic: str, report: SeoReport) -> dict[str, Any]:
        return {
            "meta_title": f"{topic} – Complete Guide & Expert Tips 2025",
            "meta_description": f"Discover everything about {topic}. "
                                 f"Expert tips, strategies, and insights to help you succeed. "
                                 f"Read now and take action.",
            "improvements": [
                f"Add '{topic}' naturally in the first 100 words",
                "Include at least 5 H2 subheadings",
                "Add a compelling CTA after each major section",
                "Include statistics and data points for E-E-A-T",
                "Add FAQ section with 5+ questions",
            ],
            "suggested_keywords": [
                f"best {topic}",
                f"{topic} guide",
                f"how to {topic}",
                f"{topic} tips",
                f"{topic} 2025",
            ],
            "suggested_tags": [topic, f"{topic} guide", "content", "digital marketing"],
            "faq_schema": [],
            "alt_text_suggestions": [
                f"Illustration showing {topic} concept",
                f"Step-by-step guide to {topic}",
            ],
            "internal_link_suggestions": [],
            "content_improvements": f"Focus on adding more depth around '{topic}'. "
                                     "Use the keywords naturally and ensure every section "
                                     "provides unique value to the reader.",
        }
