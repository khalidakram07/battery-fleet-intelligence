"""
Tiny RAG knowledge base of battery-health domain notes.

In a production system this would be a vector DB over real SOPs / spec sheets.
For the MVP we keep a small curated corpus and do lightweight keyword retrieval -
enough to show the RAG pattern (retrieve -> ground the LLM answer) without the
operational weight of a vector store. Swapping in embeddings later is a drop-in.
"""
from __future__ import annotations

import re

DOCS = [
    {
        "id": "soh-thresholds",
        "title": "State of Health (SoH) thresholds",
        "text": (
            "State of Health (SoH) expresses current usable capacity vs. rated capacity. "
            "Industry guidance: SoH above 80% is healthy, 70-80% is degraded and should be "
            "monitored, and below 70% typically warrants replacement planning. For EV and "
            "grid-storage duty, batteries below 70% SoH are considered end-of-life for the "
            "primary application but may be viable for second-life use."
        ),
    },
    {
        "id": "internal-resistance",
        "title": "Internal resistance as a failure predictor",
        "text": (
            "Rising internal resistance (measured in milliohms) is one of the earliest and "
            "strongest signals of battery degradation. A sharp increase indicates electrode "
            "corrosion, electrolyte dry-out, or sulfation. Values above ~9 mOhm on these "
            "assets correlate strongly with imminent failure and should trigger a load test."
        ),
    },
    {
        "id": "temperature",
        "title": "Temperature and accelerated aging",
        "text": (
            "Sustained operating temperatures above 35 C roughly double the rate of capacity "
            "fade for every additional 10 C (Arrhenius behavior). Sites in hot climates "
            "(e.g., Phoenix) show faster degradation. Thermal events during charging are a "
            "critical safety flag requiring immediate removal from service."
        ),
    },
    {
        "id": "cycle-life",
        "title": "Cycle count and chemistry",
        "text": (
            "LiFePO4 chemistries tolerate 3000-5000+ cycles, Li-ion NMC around 1000-2000, and "
            "lead-acid 300-700 cycles before reaching 80% SoH. High cycle counts relative to "
            "chemistry rating are a leading indicator of remaining-useful-life exhaustion."
        ),
    },
    {
        "id": "risk-bands",
        "title": "Risk bands and recommended actions",
        "text": (
            "The platform's failure-risk model outputs a 0-100 score binned into bands. "
            "Low (0-33): continue routine monitoring. Medium (34-66): schedule a load test "
            "and inspect within 30 days. High (67-100): prioritize for replacement and remove "
            "from critical duty. High-risk assets concentrated at one site usually point to an "
            "environmental or process root cause, not random failure."
        ),
    },
    {
        "id": "data-reconciliation",
        "title": "Why status can conflict across systems",
        "text": (
            "The ERP asset master, the telemetry gateway, and technician field notes often "
            "disagree. The pipeline trusts technician failure reports over a stale ERP 'Active' "
            "status, because the human on the ground sees physical signs (swelling, thermal "
            "events) before they appear in telemetry."
        ),
    },
]


def retrieve(query: str, k: int = 3):
    """Lightweight keyword overlap retrieval. Returns top-k docs."""
    q_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    scored = []
    for doc in DOCS:
        hay = set(re.findall(r"[a-z0-9]+", (doc["title"] + " " + doc["text"]).lower()))
        overlap = len(q_terms & hay)
        # small boost for title hits
        title_terms = set(re.findall(r"[a-z0-9]+", doc["title"].lower()))
        score = overlap + len(q_terms & title_terms)
        scored.append((score, doc))
    scored.sort(key=lambda x: -x[0])
    top = [d for s, d in scored if s > 0][:k]
    return top or [DOCS[0], DOCS[4]]  # sensible default context


def format_context(docs) -> str:
    return "\n\n".join(f"[{d['title']}]\n{d['text']}" for d in docs)
