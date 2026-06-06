"""
AI Fleet Analyst: a Claude agent that answers plain-English questions about the
battery fleet using STRUCTURED TOOL-USE + RAG.

Tools exposed to the model:
  - query_fleet_db(sql)       : run a read-only SELECT against the warehouse
  - get_fleet_summary()       : headline KPIs
  - get_high_risk_batteries() : top at-risk assets with drivers

RAG: before answering, we retrieve relevant battery-health domain notes
(knowledge_base.py) and inject them so answers are grounded in domain guidance,
not just raw numbers.

Graceful degradation: if ANTHROPIC_API_KEY is set we call Claude with the real
tool-use loop. If not, a deterministic fallback answers from the same tools so
the demo always works (and reviewers without a key still see real output).
"""
from __future__ import annotations

import json
import os
import re
import sqlite3

from dotenv import load_dotenv

from . import knowledge_base as kb

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "battery.db")

MODEL = os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-20241022")

# --------------------------------------------------------------------------- #
# Tools (the actual implementations the agent can call)
# --------------------------------------------------------------------------- #
FORBIDDEN_SQL = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|pragma|replace)\b", re.I)


def _connect():
    return sqlite3.connect(DB_PATH)


def query_fleet_db(sql: str) -> dict:
    """Run a read-only SELECT. Guardrailed against writes."""
    if not sql.strip().lower().startswith("select"):
        return {"error": "Only SELECT queries are allowed."}
    if FORBIDDEN_SQL.search(sql):
        return {"error": "Query contains a forbidden keyword."}
    try:
        conn = _connect()
        cur = conn.cursor()
        sql = sql.strip().rstrip(";").strip()
        cur.execute(sql + (" LIMIT 100" if "limit" not in sql.lower() else ""))
        cols = [c[0] for c in cur.description]
        rows = [dict(zip(cols, r)) for r in cur.fetchall()]
        conn.close()
        return {"columns": cols, "rows": rows, "row_count": len(rows)}
    except Exception as e:  # noqa: BLE001 - surface DB errors back to the model
        return {"error": str(e)}


def get_fleet_summary(_: dict | None = None) -> dict:
    conn = _connect()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*), ROUND(AVG(state_of_health_pct),1), ROUND(AVG(risk_score),1) FROM batteries")
    total, avg_soh, avg_risk = cur.fetchone()
    cur.execute("SELECT risk_band, COUNT(*) FROM batteries GROUP BY risk_band")
    bands = dict(cur.fetchall())
    cur.execute("SELECT site, COUNT(*) c FROM batteries WHERE risk_band='High' GROUP BY site ORDER BY c DESC LIMIT 3")
    hot_sites = [{"site": s, "high_risk": c} for s, c in cur.fetchall()]
    conn.close()
    return {
        "total_batteries": total,
        "avg_state_of_health_pct": avg_soh,
        "avg_risk_score": avg_risk,
        "risk_bands": bands,
        "top_high_risk_sites": hot_sites,
    }


def get_high_risk_batteries(args: dict | None = None) -> dict:
    limit = int((args or {}).get("limit", 10))
    res = query_fleet_db(
        "SELECT battery_id, site, chemistry, state_of_health_pct, "
        "internal_resistance_mohm, risk_score, status_reconciled "
        f"FROM batteries ORDER BY risk_score DESC LIMIT {limit}"
    )
    return res


TOOL_IMPL = {
    "query_fleet_db": lambda a: query_fleet_db(a.get("sql", "")),
    "get_fleet_summary": get_fleet_summary,
    "get_high_risk_batteries": get_high_risk_batteries,
}

TOOL_SCHEMAS = [
    {
        "name": "query_fleet_db",
        "description": "Run a read-only SQL SELECT against the `batteries` table. Columns: "
                       "battery_id, chemistry, manufacturer, site, application, install_date, "
                       "age_months, rated_capacity_ah, cycle_count, state_of_health_pct, "
                       "internal_resistance_mohm, avg_temp_c, voltage_v, status_reconciled, "
                       "risk_score, risk_band. Use this for any specific lookup, filter, or aggregate.",
        "input_schema": {
            "type": "object",
            "properties": {"sql": {"type": "string", "description": "A single SELECT statement."}},
            "required": ["sql"],
        },
    },
    {
        "name": "get_fleet_summary",
        "description": "Get headline fleet KPIs: total count, average SoH, risk-band breakdown, top high-risk sites.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_high_risk_batteries",
        "description": "Get the highest-risk batteries with their degradation drivers.",
        "input_schema": {
            "type": "object",
            "properties": {"limit": {"type": "integer", "description": "How many to return (default 10)."}},
        },
    },
]

SYSTEM_PROMPT = (
    "You are the AI Fleet Analyst for a battery management company. You help non-technical "
    "stakeholders (sales, ops, leadership) understand battery fleet health. Use the tools to "
    "ground every claim in actual data - never invent numbers. Use the provided domain context "
    "to interpret the data correctly. Answer concisely with a clear recommendation. When you cite "
    "a number, it must come from a tool result. End with a one-line 'Recommended action:' when relevant."
)


# --------------------------------------------------------------------------- #
# Live Claude path (structured tool-use loop)
# --------------------------------------------------------------------------- #
def _ask_claude(question: str, context: str) -> dict:
    import anthropic

    client = anthropic.Anthropic()
    messages = [{
        "role": "user",
        "content": f"Relevant domain context (from knowledge base):\n{context}\n\nQuestion: {question}",
    }]
    tool_trace = []

    for _ in range(6):  # cap the tool-use loop
        resp = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            tools=TOOL_SCHEMAS,
            messages=messages,
        )
        if resp.stop_reason == "tool_use":
            messages.append({"role": "assistant", "content": resp.content})
            tool_results = []
            for block in resp.content:
                if block.type == "tool_use":
                    impl = TOOL_IMPL.get(block.name)
                    result = impl(block.input) if impl else {"error": "unknown tool"}
                    tool_trace.append({"tool": block.name, "input": block.input})
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result, default=str),
                    })
            messages.append({"role": "user", "content": tool_results})
            continue
        # final text answer
        text = "".join(b.text for b in resp.content if b.type == "text")
        return {"answer": text, "mode": "claude", "tools_used": tool_trace,
                "sources": [d["title"] for d in kb.retrieve(question)]}

    return {"answer": "I wasn't able to converge on an answer. Try rephrasing.",
            "mode": "claude", "tools_used": tool_trace, "sources": []}


# --------------------------------------------------------------------------- #
# Deterministic fallback (no API key needed)
# --------------------------------------------------------------------------- #
def _fallback(question: str, context: str) -> dict:
    q = question.lower()
    summary = get_fleet_summary()
    tools_used = [{"tool": "get_fleet_summary", "input": {}}]

    if any(w in q for w in ["risk", "fail", "replace", "worst", "attention", "priority"]):
        hi = get_high_risk_batteries({"limit": 5})
        tools_used.append({"tool": "get_high_risk_batteries", "input": {"limit": 5}})
        lines = [
            f"The fleet has {summary['total_batteries']} batteries with an average State of Health "
            f"of {summary['avg_state_of_health_pct']}%. "
            f"{summary['risk_bands'].get('High', 0)} are HIGH risk, "
            f"{summary['risk_bands'].get('Medium', 0)} MEDIUM, "
            f"{summary['risk_bands'].get('Low', 0)} LOW.",
            "",
            "Top assets to action first:",
        ]
        for r in hi.get("rows", []):
            lines.append(
                f"  - {r['battery_id']} @ {r['site']}: risk {r['risk_score']}, "
                f"SoH {r['state_of_health_pct']}%, resistance {r['internal_resistance_mohm']} mOhm"
            )
        hot = summary.get("top_high_risk_sites", [])
        if hot:
            lines += ["", f"High risk clusters at: {', '.join(s['site'] for s in hot)} - "
                          "likely an environmental/process root cause worth investigating."]
        lines += ["", "Recommended action: load-test the High-risk units within 30 days and "
                      "prioritize replacement for any below 70% SoH."]
        answer = "\n".join(lines)
    elif any(w in q for w in ["site", "location", "where"]):
        res = query_fleet_db("SELECT site, COUNT(*) n, ROUND(AVG(state_of_health_pct),1) soh, "
                             "ROUND(AVG(risk_score),1) risk FROM batteries GROUP BY site ORDER BY risk DESC")
        tools_used.append({"tool": "query_fleet_db", "input": {"sql": "GROUP BY site"}})
        lines = ["Fleet health by site (worst risk first):"]
        for r in res.get("rows", []):
            lines.append(f"  - {r['site']}: {r['n']} units, avg SoH {r['soh']}%, avg risk {r['risk']}")
        lines += ["", "Recommended action: focus inspections on the top sites by average risk."]
        answer = "\n".join(lines)
    elif any(w in q for w in ["chemistry", "type", "lifepo", "lead", "nmc"]):
        res = query_fleet_db("SELECT chemistry, COUNT(*) n, ROUND(AVG(state_of_health_pct),1) soh "
                             "FROM batteries GROUP BY chemistry ORDER BY n DESC")
        tools_used.append({"tool": "query_fleet_db", "input": {"sql": "GROUP BY chemistry"}})
        lines = ["Fleet composition by chemistry:"]
        for r in res.get("rows", []):
            lines.append(f"  - {r['chemistry']}: {r['n']} units, avg SoH {r['soh']}%")
        answer = "\n".join(lines)
    else:
        answer = (
            f"Fleet snapshot: {summary['total_batteries']} batteries, average SoH "
            f"{summary['avg_state_of_health_pct']}%, average risk score {summary['avg_risk_score']}. "
            f"Risk bands -> High: {summary['risk_bands'].get('High', 0)}, "
            f"Medium: {summary['risk_bands'].get('Medium', 0)}, "
            f"Low: {summary['risk_bands'].get('Low', 0)}.\n\n"
            "Ask me about high-risk batteries, health by site, or breakdown by chemistry."
        )

    return {"answer": answer, "mode": "fallback (no API key)", "tools_used": tools_used,
            "sources": [d["title"] for d in kb.retrieve(question)]}


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def ask(question: str) -> dict:
    docs = kb.retrieve(question)
    context = kb.format_context(docs)
    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            return _ask_claude(question, context)
        except Exception as e:  # noqa: BLE001 - never let a key/network issue break the demo
            out = _fallback(question, context)
            out["mode"] = f"fallback (Claude error: {type(e).__name__})"
            return out
    return _fallback(question, context)


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "Which batteries are most likely to fail and what should we do?"
    out = ask(q)
    print(f"\n[mode: {out['mode']}]  sources: {out['sources']}\n")
    print(out["answer"])
