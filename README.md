# 🔬 Personal Health Research Agent

An AI agent that researches any health condition by autonomously searching PubMed for peer-reviewed studies and trusted clinical guidelines, then synthesises everything into a structured report with doctor questions.

## Architecture

```
User Query
    ↓
Orchestrator (Claude Sonnet)
    ├── extract_medical_terms()   — converts plain English → search terms
    ├── search_pubmed()           — NCBI E-utilities (free, no key needed)
    ├── fetch_abstract()          — fetches full abstracts for top results
    ├── search_web_guidelines()   — Mayo Clinic, NHS, CDC, WHO etc.
    └── build_report()            — formats structured markdown report
    ↓
Report: overview + treatment options (with evidence levels) + doctor questions
```

## Quick Start

### 1. Clone and install

```bash
git clone <your-repo>
cd health-agent

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set up environment

```bash
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

### 3. Run CLI

```bash
python -m agent.orchestrator
```

### 4. Run as API (optional)

```bash
uvicorn api:app --reload
# Docs at http://localhost:8000/docs
```

---

## Project Structure

```
health-agent/
├── agent/
│   └── orchestrator.py      # Main agentic loop (Claude + tools)
├── tools/
│   ├── pubmed.py            # NCBI PubMed API integration
│   ├── web_search.py        # Web search for guidelines
│   └── report.py            # Markdown report formatter
├── api.py                   # FastAPI web interface
├── requirements.txt
└── .env.example
```

---

## How the Agent Loop Works

The agent runs a ReAct-style loop (max 10 iterations):

1. **Receives** the user's plain-English symptom description
2. **Calls** `extract_medical_terms` → gets precise search terms + red flags
3. **Calls** `search_pubmed` with medical terms → gets PMIDs + metadata
4. **Calls** `fetch_abstract` for the top 2–3 highest-evidence articles
5. **Calls** `search_web_guidelines` → gets NHS/Mayo Clinic/CDC snippets
6. **Calls** `build_report` → produces the final structured report
7. **Returns** the formatted markdown + structured data

---

## Evidence Grading

The agent grades every treatment by evidence level:

| Level | Icon | Source types |
|-------|------|-------------|
| Strong | 🟢 | RCTs, Meta-analyses, Systematic reviews |
| Moderate | 🟡 | Cohort studies, Review articles |
| Emerging | 🟠 | Small studies, Case series |
| Anecdotal | 🔴 | Expert opinion, Case reports, Forums |

---

## Adding Real Web Search

The `web_search.py` tool uses mock results by default. To enable real search:

**Option A — Tavily (recommended)**
```bash
pip install tavily-python
# Add TAVILY_API_KEY to .env
```
Then uncomment the Tavily block in `tools/web_search.py`.

**Option B — Brave Search**
```bash
# Add BRAVE_API_KEY to .env
```
Then uncomment the Brave block in `tools/web_search.py`.

---

## Example Output

```
# Health Research Report: Chronic Lower Back Pain

## ⚠️ Seek Urgent Care If You Have:
- Loss of bladder or bowel control
- Severe pain after a fall or injury

## Overview
Chronic lower back pain (lasting >12 weeks) affects ~20% of adults globally...

## Treatment Options

### 🟢 Exercise Therapy
*Strong evidence (RCT / Meta-analysis)*
Structured exercise — particularly core strengthening — has the strongest evidence...

### 🟢 Cognitive Behavioural Therapy
...

## Questions to Ask Your Doctor
1. What is likely causing my specific back pain?
2. Would imaging (MRI/X-ray) change my treatment plan?
...
```

---

## Extending the Agent

**Add a memory layer** — store past queries in a vector DB (Pinecone, Chroma) so the agent remembers previous sessions.

**Add follow-up questions** — after delivering the report, put the agent back into conversation mode for Q&A.

**Add drug interaction checking** — integrate OpenFDA API as another tool.

**Add appointment scheduling** — connect Google Calendar MCP to book a doctor's appointment directly from the report.

---

## Important Disclaimer

This agent is for **informational and educational purposes only**. It surfaces publicly available research to help users have more informed conversations with healthcare professionals. It does not provide medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider.
