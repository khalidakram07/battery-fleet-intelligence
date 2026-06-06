"""
ETL pipeline: ingest 3 messy sources -> normalize -> reconcile -> validate -> load.

This is the 'wrangling messy enterprise data' + 'own data quality' part of the JD.
It produces:
  - a single unified SQLite table `batteries`
  - a `data_quality` table summarizing every check that ran
  - a printed Data Quality Report

Run:  python -m src.pipeline
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(BASE_DIR, "battery.db")

DATE_FORMATS = ["%Y-%m-%d", "%m/%d/%Y", "%d-%b-%Y", "%Y/%m/%d"]


# --------------------------------------------------------------------------- #
# Extract
# --------------------------------------------------------------------------- #
def load_erp() -> pd.DataFrame:
    df = pd.read_csv(os.path.join(DATA_DIR, "erp_export.csv"), dtype=str)
    df = df.rename(columns={
        "BatteryID": "battery_id",
        "Chemistry": "chemistry",
        "Manufacturer": "manufacturer",
        "Site": "site",
        "Application": "application",
        "InstallDate": "install_date",
        "RatedCapacity_Ah": "rated_capacity_ah",
        "AssetStatus": "erp_status",
    })
    return df


def load_api() -> pd.DataFrame:
    with open(os.path.join(DATA_DIR, "api_feed.json")) as f:
        payload = json.load(f)
    rows = []
    for a in payload["assets"]:
        t = a.get("telemetry", {})
        r = t.get("readings", {})
        rows.append({
            "battery_id": a.get("asset_id"),
            "state_of_health_pct": t.get("state_of_health"),
            "internal_resistance_mohm": t.get("internal_resistance_mohm"),
            "cycle_count": t.get("cycle_count"),
            "avg_temp_c": r.get("avg_temp_c"),
            "voltage_v": r.get("voltage_v"),
            "last_seen": a.get("last_seen"),
        })
    return pd.DataFrame(rows)


def load_field_notes() -> pd.DataFrame:
    df = pd.read_csv(os.path.join(DATA_DIR, "field_notes.csv"), dtype=str)
    return df.rename(columns={
        "battery": "battery_id",
        "tech_status": "tech_status",
        "note": "field_note",
        "inspected_on": "inspected_on",
    })


# --------------------------------------------------------------------------- #
# Transform helpers
# --------------------------------------------------------------------------- #
def parse_date(value):
    if not isinstance(value, str) or not value.strip():
        return None
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(value.strip(), fmt).date().isoformat()
        except ValueError:
            continue
    return None


def to_num(value):
    try:
        if value is None or (isinstance(value, str) and not value.strip()):
            return np.nan
        return float(value)
    except (ValueError, TypeError):
        return np.nan


def canonical_chem(value):
    if not isinstance(value, str) or not value.strip():
        return None
    key = value.strip().lower()
    mapping = {
        "lifepo4": "LiFePO4",
        "li-ion nmc": "Li-ion NMC",
        "lead-acid agm": "Lead-Acid AGM",
        "lead-acid flooded": "Lead-Acid Flooded",
    }
    return mapping.get(key, value.strip())


# --------------------------------------------------------------------------- #
# Reconcile + validate
# --------------------------------------------------------------------------- #
def run(verbose: bool = True):
    erp = load_erp()
    api = load_api()
    notes = load_field_notes()

    checks = []  # (check_name, severity, count, detail)

    # --- Clean ERP ---
    erp["chemistry"] = erp["chemistry"].map(canonical_chem)
    erp["install_date"] = erp["install_date"].map(parse_date)
    erp["rated_capacity_ah"] = erp["rated_capacity_ah"].map(to_num)

    checks.append(("ERP rows ingested", "info", len(erp), "asset master records"))
    checks.append(("Missing chemistry (ERP)", "warn", int(erp["chemistry"].isna().sum()), "imputed as 'Unknown'"))
    checks.append(("Missing site (ERP)", "warn", int(erp["site"].isna().sum()), "imputed as 'Unknown'"))
    checks.append(("Unparseable install dates", "warn", int(erp["install_date"].isna().sum()), "left null"))
    erp["chemistry"] = erp["chemistry"].fillna("Unknown")
    erp["site"] = erp["site"].fillna("Unknown")

    # --- Clean API telemetry ---
    for col in ["state_of_health_pct", "internal_resistance_mohm", "cycle_count", "avg_temp_c", "voltage_v"]:
        api[col] = api[col].map(to_num)
    corrupt_soh = int(api["state_of_health_pct"].isna().sum())
    checks.append(("API assets ingested", "info", len(api), "telemetry records"))
    checks.append(("Corrupt/missing SoH in telemetry", "warn", corrupt_soh, "imputed from fleet median"))

    # --- Merge ERP (left) + telemetry ---
    df = erp.merge(api, on="battery_id", how="left")
    missing_telemetry = int(df["state_of_health_pct"].isna().sum())
    checks.append(("Assets with NO telemetry", "fail", missing_telemetry,
                   "battery offline / not reporting - flagged for follow-up"))

    # Impute numeric gaps with median (simple, defensible 80/20 choice)
    for col in ["state_of_health_pct", "internal_resistance_mohm", "cycle_count",
                "avg_temp_c", "voltage_v", "rated_capacity_ah"]:
        median = df[col].median()
        df[col] = df[col].fillna(median)

    # --- Merge field notes + reconcile conflicting status ---
    df = df.merge(notes[["battery_id", "tech_status", "field_note"]], on="battery_id", how="left")

    def _safe(value):
        """Coerce possibly-NaN / non-string cells to a clean lowercase string."""
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return ""
        return str(value).strip().lower()

    def reconcile_status(row):
        """ERP says one thing, the technician says another. Trust the human on the
        ground for failure signals; otherwise fall back to ERP."""
        tech = _safe(row.get("tech_status"))
        erp_s = _safe(row.get("erp_status"))
        if tech in ("failed", "needs service"):
            return "Failed" if tech == "failed" else "Needs Service"
        if erp_s == "flagged":
            return "Needs Service"
        return "Active"

    df["status_reconciled"] = df.apply(reconcile_status, axis=1)

    # Count genuine conflicts (ERP active but tech says failed)
    conflicts = df[(df["erp_status"].str.lower() == "active")
                   & (df["tech_status"].str.lower() == "failed")]
    checks.append(("Status conflicts reconciled", "warn", len(conflicts),
                   "ERP 'Active' but technician 'Failed' - human signal wins"))

    # --- Range validation (battery physics sanity checks) ---
    bad_soh = int(((df["state_of_health_pct"] < 0) | (df["state_of_health_pct"] > 100)).sum())
    bad_volt = int(((df["voltage_v"] < 8) | (df["voltage_v"] > 15)).sum())
    df["state_of_health_pct"] = df["state_of_health_pct"].clip(0, 100)
    checks.append(("SoH out of [0,100] range", "warn", bad_soh, "clipped to valid range"))
    checks.append(("Voltage out of [8,15] range", "warn", bad_volt, "kept but flagged"))

    # --- Duplicates ---
    dupes = int(df.duplicated(subset=["battery_id"]).sum())
    df = df.drop_duplicates(subset=["battery_id"])
    checks.append(("Duplicate battery IDs removed", "warn", dupes, "kept first occurrence"))

    # Derived: age in months from install date
    today = datetime(2026, 6, 1).date()
    def age_months(d):
        if not d:
            return np.nan
        try:
            inst = datetime.fromisoformat(d).date()
            return round((today - inst).days / 30.0, 1)
        except (ValueError, TypeError):
            return np.nan
    df["age_months"] = df["install_date"].map(age_months)
    df["age_months"] = df["age_months"].fillna(df["age_months"].median())

    checks.append(("Unified rows loaded", "info", len(df), "clean records in `batteries` table"))

    # Completeness score (share of non-null across key fields, pre-imputation proxy)
    completeness = round(100 * (1 - missing_telemetry / max(len(df), 1)), 1)
    checks.append(("Telemetry completeness", "info", completeness, "% of assets reporting telemetry"))

    # --- Load to SQLite ---
    cols = [
        "battery_id", "chemistry", "manufacturer", "site", "application",
        "install_date", "age_months", "rated_capacity_ah", "cycle_count",
        "state_of_health_pct", "internal_resistance_mohm", "avg_temp_c",
        "voltage_v", "erp_status", "tech_status", "field_note", "status_reconciled",
    ]
    out = df[cols].copy()

    conn = sqlite3.connect(DB_PATH)
    out.to_sql("batteries", conn, if_exists="replace", index=False)

    dq = pd.DataFrame(checks, columns=["check", "severity", "value", "detail"])
    dq["ran_at"] = datetime.utcnow().isoformat()
    dq.to_sql("data_quality", conn, if_exists="replace", index=False)
    conn.commit()
    conn.close()

    if verbose:
        print("\n================ DATA QUALITY REPORT ================")
        for _, r in dq.iterrows():
            tag = {"info": "  ", "warn": "! ", "fail": "X "}.get(r["severity"], "  ")
            print(f"{tag}{r['check']:<38} {str(r['value']):>7}   {r['detail']}")
        print("=====================================================")
        print(f"Loaded {len(out)} clean records -> {DB_PATH}\n")

    return out, dq


if __name__ == "__main__":
    run()
