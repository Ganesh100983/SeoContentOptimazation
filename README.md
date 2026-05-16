# 🚀 Viral Content Generator

> **Multi-Agent AI system that researches trending content, writes high-quality articles, and auto-optimises for SEO — in one click.**

Built with **AutoGen** · **OpenAI GPT** · **Streamlit** · **SERP API** · **UV**

---

## 📸 Screenshots

### 1. Pipeline in Action – SearchAgent Researching Trending Content
![Pipeline running – SearchAgent at 10%](docs/screenshots/screenshot_1_pipeline_running.png)
> The app kicks off the three-agent pipeline. The progress bar and live status log show the **SearchAgent** querying Google, News, and YouTube in real time. The sidebar displays the full agent pipeline: SearchAgent → ContentWriterAgent → SeoOptimizationAgent.

---

### 2. Generated Content – LinkedIn Post with Meta Tags
![Generated LinkedIn post with meta tags](docs/screenshots/screenshot_2_content_output.png)
> The **ContentWriterAgent** produces a fully formatted LinkedIn post with viral hooks, numbered takeaways, a CTA question, and trending hashtags. The right panel shows live **Content Stats** (word count, reading time, keyword density) alongside editable **Meta Title** and **Meta Description** fields.

---

### 3. Full Results Dashboard – SEO Score & Content Preview
![Full results dashboard](docs/screenshots/screenshot_3_results_dashboard.png)
> The results dashboard shows a complete run: **SEO Score 58/100**, **401 words**, **2 min reading time**, **1.2% keyword density**, generated in **56.73 seconds**. The tabbed interface (Content · Research · SEO Report · Download) gives instant access to every output from the pipeline.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🔍 **Smart Research** | SERP API scans Google, News, and YouTube for trending content |
| ✍️ **Multi-Format Writing** | Blog, YouTube script, LinkedIn, Twitter thread, Instagram |
| 📊 **SEO Scoring** | 0–100 score across 4 dimensions: keyword, structure, readability, engagement |
| 🤖 **Multi-Agent** | AutoGen orchestrates 3 specialised AI agents working in sequence |
| 🌍 **Multi-Language** | Generate content in English, Spanish, French, German, Portuguese, Hindi |
| 🎬 **Bonus Assets** | YouTube titles, thumbnail text, AI image prompts |
| 💾 **Auto-Save** | Results saved as Markdown + JSON to `outputs/` |

---

## 🏗️ Architecture

```
User Input (Streamlit)
        │
        ▼
┌─────────────────┐
│  SearchAgent    │  ← SerpTool (Google + News + YouTube)
│                 │  → Trending titles, keywords, viral hooks
└────────┬────────┘
         │ structured JSON
         ▼
┌─────────────────────┐
│ ContentWriterAgent  │  ← GPT-4.1-mini
│                     │  → Full markdown content (5 formats)
└────────┬────────────┘
         │ content + metadata
         ▼
┌──────────────────────────┐
│  SeoOptimizationAgent    │  ← Algorithmic + LLM analysis
│                          │  → SEO score, meta tags, improvements
└────────┬─────────────────┘
         │
         ▼
  Streamlit UI + Download
```

---

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.12+
- [UV](https://docs.astral.sh/uv/) package manager
- OpenAI API key ([get one](https://platform.openai.com/api-keys))
- SerpAPI key ([get one](https://serpapi.com/) – optional, mock data used if missing)

### 2. Install UV
```bash
# Windows (PowerShell)
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 3. Clone & Setup
```bash
git clone https://github.com/yourname/viral-content-agent.git
cd viral-content-agent

# Create virtual environment and install dependencies
uv venv
uv sync

# Copy environment file
cp .env.example .env
# Edit .env and add your API keys
```

### 4. Configure API Keys
Open `.env` and fill in:
```env
OPENAI_API_KEY=sk-...
SERPAPI_API_KEY=...    # optional
MODEL_NAME=gpt-4.1-mini
```

### 5. Launch the App
```bash
# Streamlit UI
streamlit run ui/app.py

# Or CLI mode
uv run python main.py "AI automation for small businesses" --type blog_article --save

# GroupChat mode
uv run python main.py "Prompt engineering tips" --groupchat
```

---

## 📁 Project Structure

```
viral-content-agent/
│
├── agents/
│   ├── __init__.py
│   ├── search_agent.py           # Trend research via SERP + LLM
│   ├── content_writer_agent.py   # Multi-format content generation
│   └── seo_optimization_agent.py # SEO analysis and scoring
│
├── tools/
│   ├── __init__.py
│   └── serp_tool.py              # SerpAPI wrapper (Google + News + YouTube)
│
├── ui/
│   └── app.py                    # Streamlit UI
│
├── config/
│   ├── __init__.py
│   └── settings.py               # Env-based configuration
│
├── outputs/                      # Auto-saved content (Markdown + JSON)
│
├── main.py                       # Pipeline orchestrator + CLI
├── pyproject.toml                # UV project config
├── requirements.txt              # pip-compatible deps
├── .env.example                  # Environment template
└── README.md
```

---

## 🤖 Agent Details

### SearchAgent
Combines live SERP data with LLM analysis to produce structured content intelligence.
- Google Web (trending headlines, related searches, PAA questions)
- Google News (recent stories)
- YouTube (trending video titles)
- Output: JSON with keywords, hooks, opportunities, intent

### ContentWriterAgent
Generates platform-optimised content using research data.
- **Blog Article** – 1500–2500 words with H1/H2/H3, FAQ, CTA
- **YouTube Script** – Hook, intro, sections with B-roll cues, outro
- **LinkedIn Post** – Story-driven, whitespace-optimised
- **Twitter Thread** – Numbered, standalone tweets with hook
- **Instagram Caption** – Story body + 25+ hashtags
- Bonus: YouTube titles, thumbnail text, AI image prompts

### SeoOptimizationAgent
Two-layer analysis: fast algorithmic checks + LLM strategic advice.
- Keyword density (target: 0.5–2.5%)
- Heading structure (H1/H2/H3 balance)
- Readability (sentence length, paragraph size, lists)
- Engagement (power words, CTAs, questions)
- Meta title + description generation
- FAQ schema in JSON-LD format
- ALT text and internal link suggestions

---

## 📊 SEO Scoring

| Metric | Weight | Description |
|---|---|---|
| Keyword Score | 25% | Density in optimal 0.5–2.5% range |
| Structure Score | 30% | Headings, word count, sectioning |
| Readability Score | 25% | Sentence/paragraph length, lists |
| Engagement Score | 20% | Power words, CTAs, questions |

Grades: **A+** (≥90) · **A** (≥80) · **B** (≥70) · **C** (≥60) · **D** (<60)

---

## ⌨️ CLI Reference

```bash
# Basic usage
uv run python main.py "your topic here"

# Specify content type
uv run python main.py "AI tools" --type youtube_script

# Multi-language
uv run python main.py "marketing tips" --language Spanish

# Generate bonus assets (YouTube titles, thumbnails, image prompts)
uv run python main.py "productivity hacks" --extras

# Save output to outputs/
uv run python main.py "machine learning" --save

# Use AutoGen GroupChat mode
uv run python main.py "digital marketing" --groupchat
```

---

## 🔧 Advanced Configuration

All settings are controllable via `.env`:

| Variable | Default | Description |
|---|---|---|
| `MODEL_NAME` | `gpt-4.1-mini` | OpenAI model |
| `TEMPERATURE` | `0.7` | Generation creativity |
| `MAX_TOKENS` | `4096` | Max output tokens |
| `MAX_ROUNDS` | `15` | Agent conversation rounds |
| `MAX_RETRIES` | `3` | API retry attempts |
| `SERP_NUM_RESULTS` | `10` | Search results per query |
| `SERP_COUNTRY` | `us` | Target country for results |
| `SERP_LANGUAGE` | `en` | Result language |

---

## 🛡️ Error Handling

- All agent calls have retry logic with exponential backoff
- SERP failures fall back to high-quality mock data
- LLM JSON parsing has fallback to structured defaults
- Streamlit shows clear error messages with troubleshooting steps
- Results auto-saved before displaying in UI

---

## 🔮 Roadmap / Bonus Features

- [ ] WordPress publishing integration
- [ ] Content plagiarism checker
- [ ] PDF export
- [ ] Content calendar scheduler
- [ ] Competitor gap analysis
- [ ] A/B title testing suggestions
- [ ] Auto-translation pipeline

---

## 📄 License

MIT – free to use, modify, and distribute.

---

*Built with ❤️ using AutoGen, OpenAI, and Streamlit*
