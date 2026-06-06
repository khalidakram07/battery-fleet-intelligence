"""
FastAPI backend for the Battery Fleet Intelligence Platform.

Serves:
  GET  /                 -> interactive HTML dashboard
  GET  /api/kpis         -> headline KPIs
  GET  /api/charts       -> data for the dashboard charts
  GET  /api/batteries    -> fleet table (filterable by risk_band / site)
  GET  /api/data-quality -> data-quality report from the pipeline
  GET  /api/model        -> model metadata + feature importance
  POST /api/ask          -> ask the AI Fleet Analyst a question

Run:  uvicorn src.app:app --reload
"""
from __future__ import annotations

import os
import sqlite3

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from starlette.requests import Request

from . import agent

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "battery.db")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")

app = FastAPI(title="Battery Fleet Intelligence Platform")
templates = Jinja2Templates(directory=TEMPLATES_DIR)
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def q(sql: str, params: tuple = ()):  # small query helper -> list[dict]
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    conn.close()
    return rows


def _db_ready() -> bool:
    """Ready means the warehouse exists AND has been scored by the model
    (risk_score present). A half-built DB is treated as not ready so the UI
    shows the build instructions instead of a 500."""
    if not os.path.exists(DB_PATH):
        return False
    try:
        q("SELECT risk_score FROM batteries LIMIT 1")
        return True
    except Exception:
        return False


class AskBody(BaseModel):
    question: str


@app.on_event("startup")
def _ensure_built():
    """On a fresh cloud deploy the data + DB don't exist (they're gitignored).
    Build them once on startup so the app is self-contained on any free host."""
    if _db_ready():
        return
    try:
        from . import generate_data, pipeline, ml_model
        print("[startup] No database found - building data, pipeline, and model …")
        generate_data.main()
        pipeline.run(verbose=False)
        ml_model.train_and_score(verbose=False)
        print("[startup] Build complete.")
    except Exception as e:  # noqa: BLE001 - log but don't crash the web process
        print(f"[startup] Build failed: {e}")


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "ready": _db_ready()})


@app.get("/api/kpis")
def kpis():
    if not _db_ready():
        return {"error": "Database not built. Run: python -m src.pipeline && python -m src.ml_model"}
    row = q("SELECT COUNT(*) total, ROUND(AVG(state_of_health_pct),1) avg_soh, "
            "ROUND(AVG(risk_score),1) avg_risk, "
            "SUM(CASE WHEN risk_band='High' THEN 1 ELSE 0 END) high_risk FROM batteries")[0]
    model = {m["metric"]: m["value"] for m in q("SELECT metric, value FROM model_meta")}
    return {**row, "model": model}


@app.get("/api/charts")
def charts():
    if not _db_ready():
        return {"error": "Database not built."}
    return {
        "risk_bands": q("SELECT risk_band label, COUNT(*) value FROM batteries GROUP BY risk_band"),
        "by_site": q("SELECT site label, COUNT(*) value, ROUND(AVG(risk_score),1) avg_risk "
                     "FROM batteries GROUP BY site ORDER BY avg_risk DESC"),
        "by_chemistry": q("SELECT chemistry label, COUNT(*) value, ROUND(AVG(state_of_health_pct),1) avg_soh "
                          "FROM batteries GROUP BY chemistry ORDER BY value DESC"),
        "soh_vs_resistance": q("SELECT state_of_health_pct x, internal_resistance_mohm y, "
                               "risk_band band FROM batteries"),
        "feature_importance": q("SELECT feature label, importance value FROM feature_importance "
                                "ORDER BY importance DESC"),
    }


@app.get("/api/batteries")
def batteries(risk_band: str = Query(None), site: str = Query(None), limit: int = Query(50)):
    if not _db_ready():
        return {"error": "Database not built."}
    where, params = [], []
    if risk_band:
        where.append("risk_band = ?")
        params.append(risk_band)
    if site:
        where.append("site = ?")
        params.append(site)
    clause = ("WHERE " + " AND ".join(where)) if where else ""
    rows = q(f"SELECT battery_id, site, chemistry, application, age_months, "
             f"state_of_health_pct, internal_resistance_mohm, risk_score, risk_band, "
             f"status_reconciled FROM batteries {clause} ORDER BY risk_score DESC LIMIT ?",
             tuple(params) + (limit,))
    return {"rows": rows, "count": len(rows)}


@app.get("/api/data-quality")
def data_quality():
    if not _db_ready():
        return {"error": "Database not built."}
    return {"checks": q("SELECT check, severity, value, detail FROM data_quality")}


@app.get("/api/model")
def model():
    if not _db_ready():
        return {"error": "Database not built."}
    return {
        "meta": {m["metric"]: m["value"] for m in q("SELECT metric, value FROM model_meta")},
        "feature_importance": q("SELECT feature, importance FROM feature_importance ORDER BY importance DESC"),
    }


@app.post("/api/ask")
def ask(body: AskBody):
    if not _db_ready():
        return {"error": "Database not built. Run the pipeline and model first."}
    return agent.ask(body.question)
