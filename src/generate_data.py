"""
Generate synthetic battery-fleet data across THREE messy 'enterprise sources'.

This mimics the real-world problem in the JD: data lives in different systems
(an ERP export, a telemetry API feed, and a hand-maintained spreadsheet),
each with its own schema, gaps, and conflicting values. The pipeline's job is
to reconcile them into one trustworthy dataset.

Sources produced:
  data/erp_export.csv   -> "Epicor-style" asset master (CSV, inconsistent casing,
                            missing values, mixed date formats)
  data/api_feed.json    -> telemetry feed (semi-structured JSON, nested readings)
  data/field_notes.csv  -> technician spreadsheet (free-text, conflicting status)

Run:  python -m src.generate_data
"""
from __future__ import annotations

import json
import os
import random
from datetime import datetime, timedelta

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

N_BATTERIES = 240

CHEMISTRIES = ["LiFePO4", "Li-ion NMC", "Lead-Acid AGM", "Lead-Acid Flooded"]
SITES = ["Willowbrook IL", "Detroit MI", "Phoenix AZ", "Reno NV", "Atlanta GA", "Munich DE"]
APPLICATIONS = ["EV Fleet", "Grid Storage", "Dealership Diagnostics", "OEM Test Lab", "Backup Power"]
MANUFACTURERS = ["Midtronics", "CellCorp", "VoltPrime", "AmpereWorks"]


def _maybe_blank(value, p=0.06):
    """Randomly drop a value to simulate missing data."""
    return "" if random.random() < p else value


def _messy_date(dt: datetime) -> str:
    """Return a date string in one of several inconsistent formats."""
    fmt = random.choice(["%Y-%m-%d", "%m/%d/%Y", "%d-%b-%Y", "%Y/%m/%d"])
    return dt.strftime(fmt)


def build_fleet():
    """Create the 'ground truth' fleet, then degrade it into 3 messy sources."""
    fleet = []
    base_date = datetime(2026, 6, 1)

    for i in range(1, N_BATTERIES + 1):
        battery_id = f"BAT-{i:04d}"
        chem = random.choice(CHEMISTRIES)
        install = base_date - timedelta(days=random.randint(30, 1800))
        age_months = round((base_date - install).days / 30.0, 1)

        # Health drivers
        rated_capacity = random.choice([100, 150, 200, 280, 320])  # Ah
        cycle_count = int(np.clip(np.random.normal(age_months * 22, 120), 5, 4000))
        # State of Health degrades with age, cycles, heat
        heat_stress = 1.0 if "Phoenix" in random.choice(SITES) else 0.0
        soh = 100 - (age_months * 0.9) - (cycle_count * 0.004) - np.random.normal(0, 3)
        soh = float(np.clip(soh, 35, 100))
        internal_resistance = round(float(np.clip(2.5 + (100 - soh) * 0.12 + np.random.normal(0, 0.8), 1.5, 25)), 2)
        avg_temp_c = round(float(np.clip(np.random.normal(28, 8), 5, 55)), 1)
        voltage = round(float(np.clip(np.random.normal(12.6, 0.6), 9.5, 14.0)), 2)

        # "Truth" failure label: low SoH + high resistance + age => failed/at risk
        risk_score = (
            (100 - soh) * 0.05
            + max(0, internal_resistance - 6) * 0.20
            + max(0, avg_temp_c - 35) * 0.06
            + (cycle_count / 4000) * 0.8
        )
        failed = 1 if (risk_score + np.random.normal(0, 0.15)) > 1.4 else 0

        fleet.append({
            "battery_id": battery_id,
            "chemistry": chem,
            "manufacturer": random.choice(MANUFACTURERS),
            "site": random.choice(SITES),
            "application": random.choice(APPLICATIONS),
            "install_date": install,
            "age_months": age_months,
            "rated_capacity_ah": rated_capacity,
            "cycle_count": cycle_count,
            "state_of_health_pct": round(soh, 1),
            "internal_resistance_mohm": internal_resistance,
            "avg_temp_c": avg_temp_c,
            "voltage_v": voltage,
            "failed": failed,
        })
    return fleet


def write_erp_export(fleet):
    """Epicor-style asset master as a messy CSV (the 'system of record')."""
    import csv
    path = os.path.join(DATA_DIR, "erp_export.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "BatteryID", "Chemistry", "Manufacturer", "Site",
            "Application", "InstallDate", "RatedCapacity_Ah", "AssetStatus",
        ])
        for b in fleet:
            # Inconsistent casing + occasional blanks + mixed date formats
            chem = random.choice([b["chemistry"], b["chemistry"].lower(), b["chemistry"].upper()])
            status = "Active" if b["failed"] == 0 else random.choice(["Active", "Active", "Flagged"])
            w.writerow([
                b["battery_id"],
                _maybe_blank(chem),
                _maybe_blank(b["manufacturer"]),
                _maybe_blank(b["site"], p=0.08),
                b["application"],
                _messy_date(b["install_date"]),
                _maybe_blank(b["rated_capacity_ah"]),
                status,
            ])
    return path


def write_api_feed(fleet):
    """Telemetry API feed as semi-structured JSON with nested readings."""
    path = os.path.join(DATA_DIR, "api_feed.json")
    records = []
    for b in fleet:
        # ~5% of telemetry is missing entirely (battery offline)
        if random.random() < 0.05:
            continue
        rec = {
            "asset_id": b["battery_id"],
            "telemetry": {
                "state_of_health": b["state_of_health_pct"],
                "internal_resistance_mohm": b["internal_resistance_mohm"],
                "cycle_count": b["cycle_count"],
                "readings": {
                    "avg_temp_c": b["avg_temp_c"],
                    "voltage_v": b["voltage_v"],
                },
            },
            "last_seen": (datetime(2026, 6, 1) - timedelta(hours=random.randint(0, 240))).isoformat() + "Z",
        }
        # Occasionally corrupt a numeric field to a string (real feeds do this)
        if random.random() < 0.04:
            rec["telemetry"]["state_of_health"] = "N/A"
        records.append(rec)
    random.shuffle(records)
    with open(path, "w") as f:
        json.dump({"source": "telemetry-gateway", "exported_at": "2026-06-01T00:00:00Z", "assets": records}, f, indent=2)
    return path


def write_field_notes(fleet):
    """Technician spreadsheet: free-text notes + a status that sometimes CONFLICTS
    with the ERP, so the pipeline has to reconcile."""
    import csv
    path = os.path.join(DATA_DIR, "field_notes.csv")
    notes_failed = [
        "Swollen casing, pulled from service",
        "Will not hold charge",
        "High resistance on load test",
        "Replaced under warranty",
        "Thermal event during charge",
    ]
    notes_ok = [
        "Routine check - OK",
        "Cleaned terminals",
        "Within spec",
        "Firmware updated",
        "",
    ]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["battery", "tech_status", "note", "inspected_on"])
        # Only ~70% of fleet has field notes
        for b in fleet:
            if random.random() < 0.30:
                continue
            if b["failed"] == 1:
                status = random.choice(["Failed", "Failed", "Needs Service", "Active"])  # last one = conflict
                note = random.choice(notes_failed)
            else:
                status = random.choice(["Active", "Active", "Needs Service"])  # occasional false alarm
                note = random.choice(notes_ok)
            w.writerow([
                b["battery_id"],
                status,
                note,
                _messy_date(datetime(2026, 6, 1) - timedelta(days=random.randint(0, 120))),
            ])
    return path


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    fleet = build_fleet()
    p1 = write_erp_export(fleet)
    p2 = write_api_feed(fleet)
    p3 = write_field_notes(fleet)
    n_failed = sum(b["failed"] for b in fleet)
    print(f"Generated {len(fleet)} batteries ({n_failed} failed/at-risk in ground truth).")
    print(f"  ERP export    -> {p1}")
    print(f"  API feed      -> {p2}")
    print(f"  Field notes   -> {p3}")


if __name__ == "__main__":
    main()
