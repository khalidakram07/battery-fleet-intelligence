# 🔋 Battery Fleet Intelligence Platform

An end-to-end tool that takes **messy battery data from three different "enterprise systems"**, reconciles it into one trustworthy dataset, scores every battery's **failure risk** with a machine-learning model, and lets a non-technical stakeholder **ask questions in plain English** through an AI analyst powered by the Anthropic Claude API.

> Built as a portfolio project for a **Data & AI Engineer** role in the battery-management space. It deliberately spans the four things that job asks for: building with AI, wrangling messy enterprise data, dashboards, and turning a vague business ask into a working tool.

![dashboard](docs/dashboard.png)

---

## The business problem

A battery fleet (EV, grid storage, dealership diagnostics, OEM test labs) is tracked across systems that don't agree with each other:

- an **ERP asset master** (inconsistent casing, missing fields, mixed date formats),
- a **telemetry API feed** (semi-structured JSON, offline assets, corrupt values),
- and **technician field notes** (free text, status that conflicts with the ERP).

The vague ask: *"we need better visibility into which batteries are about to fail."*

This project turns that into a scoped, working answer.

---

## What it does

**1. Data pipeline & quality** (`src/pipeline.py`)
Ingests all three sources, normalizes schemas, parses mixed date formats, reconciles conflicting status (the technician's failure call beats a stale ERP "Active"), imputes gaps, runs **automated validation checks**, and loads a clean table into SQLite. Every check is logged to a **Data Quality Report** surfaced on the dashboard.

**2. Failure-risk model** (`src/ml_model.py`)
A `RandomForestClassifier` scores each battery 0–100 and bins it into Low / Medium / High. Kept simple and **explainable** (feature importances are shown in the UI) — an 80/20 first model bootstrapped from operational signals.

**3. AI Fleet Analyst** (`src/agent.py`)
A Claude agent with **structured tool-use** — it can call `query_fleet_db`, `get_fleet_summary`, and `get_high_risk_batteries` — plus a small **RAG** knowledge base of battery-health domain notes so answers are grounded in domain guidance, not just raw numbers. Ask *"which batteries are most likely to fail and what should we do?"* and it queries the warehouse, interprets the result, and gives a recommendation.
Works **with or without an API key**: if `ANTHROPIC_API_KEY` is set it runs the real tool-use loop; otherwise a deterministic fallback answers from the same tools so the demo always works.

**4. Interactive dashboard** (`src/app.py` + `templates/index.html`)
A FastAPI backend serving an HTML/Chart.js dashboard: KPI cards, risk distribution, risk-by-site, an SoH-vs-resistance degradation scatter, feature-importance, a filterable fleet register, the data-quality report, and the AI analyst chat box.

---

## Architecture

```
  3 messy sources              ETL + data quality            serving layer
 ┌──────────────┐        ┌──────────────────────────┐     ┌────────────────────┐
 │ erp_export.csv│──┐    │ normalize · reconcile     │     │ FastAPI            │
 │ api_feed.json │──┼──▶ │ validate · impute · load  │──▶  │  /api/kpis,charts, │──▶ HTML dashboard
 │ field_notes.csv│─┘    │ → SQLite (batteries)      │     │  batteries, ask    │     (Chart.js)
 └──────────────┘        └──────────────────────────┘     └─────────┬──────────┘
                                     │                               │
                          ┌──────────▼─────────┐         ┌───────────▼───────────┐
                          │ RandomForest model  │         │ Claude agent           │
                          │ risk_score + band   │         │ tool-use + RAG (+fallbk)│
                          └─────────────────────┘         └────────────────────────┘
```

---

## Quick start

```bash
# 1. install
pip install -r requirements.txt

# 2. build the data + model (generates data, runs ETL, trains model)
python build.py

# 3. (optional) enable live Claude answers
cp .env.example .env        # then paste your ANTHROPIC_API_KEY

# 4. run the dashboard
uvicorn src.app:app --reload
# open http://127.0.0.1:8000
```

No API key? The AI analyst still works in fallback mode — every other feature is unaffected.

### Try the agent from the CLI
```bash
python -m src.agent "Which site needs the most attention?"
```

---

## Tech stack

| Layer        | Tools |
|--------------|-------|
| Language     | Python 3.10+ |
| Data / ML    | pandas, NumPy, scikit-learn |
| AI           | Anthropic Claude API (tool-use), lightweight RAG |
| Backend      | FastAPI, Uvicorn |
| Storage      | SQLite |
| Frontend     | HTML + Chart.js (single file, no build step) |

---

## How this maps to the role

| Job requirement | Where it shows up |
|---|---|
| AI tools & agents with LLM APIs + tool-use | `src/agent.py` — Claude tool-use loop |
| RAG pipelines & prompt engineering | `src/knowledge_base.py` + grounded system prompt |
| Pipelines connecting enterprise systems | `src/pipeline.py` — 3 sources → unified table |
| Own data quality / reconcile conflicts | automated checks + Data Quality Report |
| SQL + Python (pandas/NumPy) at scale | throughout |
| Interactive dashboards (HTML when BI isn't the fit) | `templates/index.html` |
| Visualizations that drive decisions | risk-by-site, degradation scatter, feature importance |
| ML embedded in the product | `src/ml_model.py` failure-risk scoring |
| Translate vague asks into scoped deliverables | this README's problem framing |

---

## Notes & next steps

- **Data is synthetic** (`src/generate_data.py`, fixed seed) so the repo is self-contained and safe to share.
- The RAG layer uses keyword retrieval for the MVP; swapping in embeddings + a vector store is a drop-in upgrade.
- A natural extension is a **Power BI** version of the same model output — the JD explicitly values HTML dashboards *when Power BI isn't the right fit*, and this shows that judgment.

---

*Synthetic data only. Not affiliated with any battery manufacturer; built independently as a portfolio demonstration.*
