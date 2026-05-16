"""Streamlit UI – Viral Content Generator."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

# ── Path fix for imports ───────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import settings
from main import ContentPipeline, PipelineResult


# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Viral Content Generator",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": "# Viral Content Generator v0.1\nPowered by AutoGen + OpenAI"},
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────

st.markdown(
    """
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        text-align: center;
        color: white;
    }
    .metric-card {
        background: #1e1e2e;
        border: 1px solid #2d2d44;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .score-badge {
        font-size: 3rem;
        font-weight: 900;
        background: linear-gradient(135deg, #00d4aa, #0096ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .agent-step {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        margin: 0.25rem 0;
    }
    .tag-pill {
        display: inline-block;
        background: #0f3460;
        color: #00d4aa;
        border-radius: 20px;
        padding: 0.2rem 0.7rem;
        margin: 0.2rem;
        font-size: 0.85rem;
    }
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #00d4aa, #0096ff);
    }
</style>
""",
    unsafe_allow_html=True,
)


# ── Session state helpers ──────────────────────────────────────────────────────

def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "pipeline_result": None,
        "is_running": False,
        "progress_messages": [],
        "error": None,
        "api_keys_valid": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ── Sidebar ────────────────────────────────────────────────────────────────────

def render_sidebar() -> dict[str, Any]:
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")

        # API keys
        with st.expander("🔑 API Keys", expanded=not st.session_state.api_keys_valid):
            openai_key = st.text_input(
                "OpenAI API Key",
                value=settings.OPENAI_API_KEY,
                type="password",
                placeholder="sk-...",
            )
            serp_key = st.text_input(
                "SerpAPI Key",
                value=settings.SERPAPI_API_KEY,
                type="password",
                placeholder="Enter SerpAPI key...",
            )
            if st.button("Validate Keys", use_container_width=True):
                if openai_key:
                    settings.OPENAI_API_KEY = openai_key
                    settings.SERPAPI_API_KEY = serp_key
                    st.session_state.api_keys_valid = True
                    st.success("Keys saved for this session!")
                else:
                    st.error("OpenAI API key is required")

        st.divider()

        # Content settings
        st.markdown("### 📝 Content Settings")
        content_type = st.selectbox(
            "Content Type",
            options=settings.SUPPORTED_CONTENT_TYPES,
            format_func=lambda x: {
                "blog_article": "📄 Blog Article",
                "youtube_script": "🎬 YouTube Script",
                "linkedin_post": "💼 LinkedIn Post",
                "twitter_thread": "🐦 Twitter/X Thread",
                "instagram_caption": "📸 Instagram Caption",
            }.get(x, x),
        )

        language = st.selectbox(
            "Output Language",
            options=settings.SUPPORTED_LANGUAGES,
        )

        st.divider()

        # Advanced
        with st.expander("🛠️ Advanced Options"):
            model_name = st.text_input(
                "Model",
                value=settings.MODEL_NAME,
                help="OpenAI model to use",
            )
            generate_extras = st.toggle(
                "Generate Bonus Assets",
                value=False,
                help="YouTube titles, thumbnail text, AI image prompts",
            )
            save_output = st.toggle("Auto-save to outputs/", value=True)
            temperature = st.slider(
                "Creativity",
                min_value=0.0,
                max_value=1.0,
                value=settings.TEMPERATURE,
                step=0.1,
                help="Higher = more creative, Lower = more factual",
            )

        if model_name != settings.MODEL_NAME:
            settings.MODEL_NAME = model_name
        if temperature != settings.TEMPERATURE:
            settings.TEMPERATURE = temperature

        st.divider()

        # Agent status
        st.markdown("### 🤖 Agent Pipeline")
        for step, icon, label in [
            (1, "🔍", "SearchAgent"),
            (2, "✍️", "ContentWriterAgent"),
            (3, "📊", "SeoOptimizationAgent"),
        ]:
            st.markdown(f"{icon} **{label}**")

        return {
            "content_type": content_type,
            "language": language,
            "generate_extras": generate_extras,
            "save_output": save_output,
        }


# ── SEO score display ─────────────────────────────────────────────────────────

def render_seo_score(seo_report: dict[str, Any]) -> None:
    score = seo_report.get("overall_score", 0)
    grade_map = {
        range(90, 101): ("A+", "#00d4aa"),
        range(80, 90): ("A", "#4caf50"),
        range(70, 80): ("B", "#8bc34a"),
        range(60, 70): ("C", "#ff9800"),
        range(0, 60): ("D", "#f44336"),
    }
    grade, colour = "D", "#f44336"
    for r, (g, c) in grade_map.items():
        if score in r:
            grade, colour = g, c
            break

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Overall Score", f"{score}/100", help="Combined SEO score")
        st.progress(score / 100)
    with col2:
        st.metric("Keyword Score", f"{seo_report.get('keyword_score', 0)}/100")
        st.progress(seo_report.get("keyword_score", 0) / 100)
    with col3:
        st.metric("Structure Score", f"{seo_report.get('structure_score', 0)}/100")
        st.progress(seo_report.get("structure_score", 0) / 100)
    with col4:
        st.metric("Readability", f"{seo_report.get('readability_score', 0)}/100")
        st.progress(seo_report.get("readability_score", 0) / 100)
    with col5:
        st.metric("Engagement", f"{seo_report.get('engagement_score', 0)}/100")
        st.progress(seo_report.get("engagement_score", 0) / 100)

    # Grade badge
    st.markdown(
        f'<div style="text-align:center; margin: 1rem 0;">'
        f'<span style="font-size:2.5rem; font-weight:900; color:{colour}">Grade: {grade}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ── Content tabs ──────────────────────────────────────────────────────────────

def render_content_tabs(result: PipelineResult) -> None:
    seo = result.seo_report
    content = result.final_content

    tab_labels = ["📄 Content", "🔍 Research", "📊 SEO Report", "📥 Download"]
    if seo.get("youtube_titles"):
        tab_labels.append("🎬 Bonus Assets")

    tabs = st.tabs(tab_labels)

    # ── Tab 1: Content ────────────────────────────────────────────────────────
    with tabs[0]:
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown("### Content Preview")
            st.markdown(content, unsafe_allow_html=False)
        with col2:
            st.markdown("### Content Stats")
            st.metric("Word Count", seo.get("word_count", len(content.split())))
            st.metric(
                "Reading Time",
                f"{seo.get('reading_time_minutes', 1)} min",
            )
            st.metric(
                "Keyword Density",
                f"{seo.get('keyword_density', 0.0):.1f}%",
            )

            breakdown = seo.get("score_breakdown", {})
            if breakdown:
                st.markdown("#### Document Structure")
                st.write(f"H1 headings: {breakdown.get('h1_count', 0)}")
                st.write(f"H2 headings: {breakdown.get('h2_count', 0)}")
                st.write(f"H3 headings: {breakdown.get('h3_count', 0)}")
                st.write(f"Avg sentence: {breakdown.get('avg_sentence_words', 0)} words")

            st.markdown("#### Meta Tags")
            st.text_area("Meta Title", value=seo.get("meta_title", ""), height=70)
            st.text_area("Meta Description", value=seo.get("meta_description", ""), height=90)

    # ── Tab 2: Research ───────────────────────────────────────────────────────
    with tabs[1]:
        search = result.search_data
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### 🔥 Trending Titles")
            for title in search.get("trending_titles", []):
                st.markdown(f"- {title}")

            st.markdown("### 🪝 Viral Hooks")
            for hook in search.get("viral_hooks", []):
                st.markdown(f"- {hook}")

            st.markdown("### 📰 Recent News")
            for news in search.get("recent_news", []):
                st.markdown(f"- {news}")

        with col2:
            st.markdown("### 🔑 Keywords")
            kw_pills = " ".join(
                f'<span class="tag-pill">{kw}</span>'
                for kw in search.get("keywords", [])
            )
            st.markdown(kw_pills, unsafe_allow_html=True)

            st.markdown("### 🎬 YouTube Trends")
            for yt in search.get("youtube_trends", []):
                st.markdown(f"- {yt}")

            st.markdown("### ❓ People Also Ask")
            for q in search.get("related_questions", []):
                st.markdown(f"- {q}")

            st.markdown("### 💡 Content Opportunities")
            for opp in search.get("content_opportunities", []):
                st.markdown(f"- {opp}")

    # ── Tab 3: SEO Report ─────────────────────────────────────────────────────
    with tabs[2]:
        st.markdown("### SEO Score Breakdown")
        render_seo_score(seo)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### 🚀 Improvement Suggestions")
            for i, improvement in enumerate(seo.get("improvements", []), 1):
                st.markdown(f"**{i}.** {improvement}")

            st.markdown("### 🏷️ Suggested Tags")
            tag_pills = " ".join(
                f'<span class="tag-pill">{tag}</span>'
                for tag in seo.get("suggested_tags", [])
            )
            st.markdown(tag_pills, unsafe_allow_html=True)

            st.markdown("### 🔑 Semantic Keywords")
            for kw in seo.get("suggested_keywords", []):
                st.markdown(f"- {kw}")

        with col2:
            faq = seo.get("faq_schema", [])
            if faq:
                st.markdown("### ❓ FAQ Schema")
                for item in faq:
                    with st.expander(item.get("question", "Q")):
                        st.write(item.get("answer", ""))

            alt_texts = seo.get("alt_text_suggestions", [])
            if alt_texts:
                st.markdown("### 🖼️ ALT Text Suggestions")
                for alt in alt_texts:
                    st.markdown(f"- {alt}")

            links = seo.get("internal_link_suggestions", [])
            if links:
                st.markdown("### 🔗 Internal Link Suggestions")
                for link in links:
                    st.markdown(f"- {link}")

    # ── Tab 4: Download ────────────────────────────────────────────────────────
    with tabs[3]:
        st.markdown("### 📥 Download Your Content")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.download_button(
                label="📄 Download Markdown",
                data=content.encode("utf-8"),
                file_name=f"{result.topic[:30]}_{datetime.now():%Y%m%d}.md",
                mime="text/markdown",
                use_container_width=True,
            )

        with col2:
            json_data = json.dumps(result.to_dict(), indent=2, ensure_ascii=False)
            st.download_button(
                label="📋 Download JSON",
                data=json_data.encode("utf-8"),
                file_name=f"{result.topic[:30]}_{datetime.now():%Y%m%d}.json",
                mime="application/json",
                use_container_width=True,
            )

        with col3:
            # Build full report as text
            report_text = f"""# {seo.get('meta_title', result.topic)}

{content}

---
## SEO Report
Score: {result.seo_score}/100
Meta Title: {seo.get('meta_title', '')}
Meta Description: {seo.get('meta_description', '')}

### Keywords
{', '.join(seo.get('suggested_keywords', []))}

### Improvements
{chr(10).join('- ' + i for i in seo.get('improvements', []))}
"""
            st.download_button(
                label="📊 Download Full Report",
                data=report_text.encode("utf-8"),
                file_name=f"{result.topic[:30]}_report_{datetime.now():%Y%m%d}.txt",
                mime="text/plain",
                use_container_width=True,
            )

        st.markdown("---")
        st.markdown("**Hashtags for social media:**")
        hashtags = " ".join(result.search_data.get("trending_hashtags", []))
        st.code(hashtags, language=None)

    # ── Tab 5: Bonus Assets (optional) ────────────────────────────────────────
    if len(tabs) > 4:
        with tabs[4]:
            st.markdown("### 🎬 YouTube Titles")
            yt_titles = seo.get("youtube_titles", [])
            for i, title in enumerate(yt_titles, 1):
                col1, col2 = st.columns([8, 2])
                col1.markdown(f"**{i}.** {title}")
                col2.button(
                    "Copy",
                    key=f"copy_yt_{i}",
                    help=title,
                    use_container_width=True,
                )

            thumbnail = seo.get("thumbnail_text")
            if thumbnail:
                st.markdown("### 🖼️ Thumbnail Text")
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Main Text", thumbnail.get("main_text", ""))
                col2.metric("Sub Text", thumbnail.get("sub_text", ""))
                col3.metric("Accent Badge", thumbnail.get("accent", ""))
                col4.metric("Colour", thumbnail.get("colour", ""))

            img_prompts = seo.get("image_prompts", [])
            if img_prompts:
                st.markdown("### 🎨 AI Image Prompts")
                for i, prompt in enumerate(img_prompts, 1):
                    st.text_area(f"Image {i}", value=prompt, height=80, key=f"img_{i}")


# ── Main app ──────────────────────────────────────────────────────────────────

def main() -> None:
    init_session_state()

    # Header
    st.markdown(
        """
<div class="main-header">
    <h1 style="font-size:2.5rem; margin:0">🚀 Viral Content Generator</h1>
    <p style="opacity:0.85; margin-top:0.5rem; font-size:1.1rem">
        Multi-Agent AI · AutoGen · GPT-4 · SERP Research · SEO Optimisation
    </p>
</div>
""",
        unsafe_allow_html=True,
    )

    # Sidebar
    config = render_sidebar()

    # Main input area
    with st.container():
        col1, col2 = st.columns([3, 1])
        with col1:
            topic = st.text_input(
                "Enter your content topic or seed keyword",
                placeholder="e.g. AI automation for small businesses",
                help="Be specific for better results",
            )
        with col2:
            additional = st.text_input(
                "Extra instructions (optional)",
                placeholder="e.g. target beginners",
            )

        col_btn1, col_btn2 = st.columns([3, 1])
        with col_btn1:
            generate_btn = st.button(
                "🚀 Generate Viral Content",
                type="primary",
                use_container_width=True,
                disabled=st.session_state.is_running or not topic,
            )
        with col_btn2:
            if st.button("🗑️ Clear", use_container_width=True):
                st.session_state.pipeline_result = None
                st.session_state.error = None
                st.rerun()

    # Validation warning
    if not settings.OPENAI_API_KEY:
        st.warning(
            "⚠️ OpenAI API key not configured. "
            "Add it in the sidebar or set OPENAI_API_KEY in your .env file."
        )
        st.stop()

    # ── Pipeline execution ────────────────────────────────────────────────────
    if generate_btn and topic and not st.session_state.is_running:
        st.session_state.is_running = True
        st.session_state.pipeline_result = None
        st.session_state.error = None

        progress_bar = st.progress(0)
        status_text = st.empty()
        agent_log = st.empty()

        messages_collected: list[str] = []

        def progress_callback(msg: str, pct: int) -> None:
            progress_bar.progress(pct / 100)
            status_text.info(f"⚡ {msg}")
            messages_collected.append(f"[{pct}%] {msg}")
            with agent_log.container():
                for m in messages_collected[-6:]:
                    st.caption(m)

        try:
            pipeline = ContentPipeline()
            result: PipelineResult = pipeline.run_sync(
                topic=topic,
                content_type=config["content_type"],
                language=config["language"],
                additional_instructions=additional,
                progress_callback=progress_callback,
                generate_extras=config["generate_extras"],
            )

            if config["save_output"]:
                try:
                    result.save()
                except Exception as save_err:
                    st.warning(f"Could not auto-save: {save_err}")

            st.session_state.pipeline_result = result
            progress_bar.progress(1.0)
            status_text.success(
                f"✅ Done in {result.elapsed_seconds}s  |  "
                f"SEO Score: {result.seo_score}/100  |  "
                f"Words: {result.content_data.get('word_count', 0)}"
            )

        except Exception as exc:
            st.session_state.error = str(exc)
            progress_bar.empty()
            status_text.empty()

        finally:
            st.session_state.is_running = False
            agent_log.empty()

    # ── Error display ─────────────────────────────────────────────────────────
    if st.session_state.error:
        st.error(f"Pipeline Error: {st.session_state.error}")
        with st.expander("Troubleshooting"):
            st.markdown("""
- Ensure `OPENAI_API_KEY` is set correctly
- Check your SerpAPI key (or it will use mock data)
- Verify your internet connection
- Check the model name in Advanced Options
""")

    # ── Result display ─────────────────────────────────────────────────────────
    if st.session_state.pipeline_result:
        result: PipelineResult = st.session_state.pipeline_result

        # Quick stats bar
        st.markdown("---")
        q1, q2, q3, q4, q5 = st.columns(5)
        q1.metric("SEO Score", f"{result.seo_score}/100")
        q2.metric("Words", result.content_data.get("word_count", 0))
        q3.metric(
            "Reading Time",
            f"{result.seo_report.get('reading_time_minutes', 1)} min",
        )
        q4.metric(
            "Keyword Density",
            f"{result.seo_report.get('keyword_density', 0):.1f}%",
        )
        q5.metric(
            "Generated In",
            f"{result.elapsed_seconds}s",
        )

        # Full results
        render_content_tabs(result)

    # ── Empty state ───────────────────────────────────────────────────────────
    elif not st.session_state.is_running:
        st.markdown(
            """
<div style="text-align:center; padding: 3rem; opacity: 0.7;">
    <div style="font-size: 4rem">🚀</div>
    <h3>Ready to generate viral content</h3>
    <p>Enter a topic above and click <strong>Generate Viral Content</strong></p>
    <p>The AI pipeline will research → write → optimise your content automatically</p>
</div>
""",
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
