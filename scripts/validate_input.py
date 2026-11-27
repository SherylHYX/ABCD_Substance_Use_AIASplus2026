"""Validate the prepared longitudinal CSV without emitting participant records."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def validate_input(path, cfg, paper_schema=False):
    settings = cfg.get("abcd_data", {})
    schema = json.loads((ROOT / "docs/input_schema.json").read_text())
    with Path(path).open(newline="") as f:
        header = next(csv.reader(f), [])
    if len(set(header)) != len(header):
        raise ValueError("Duplicate column names in CSV header.")
    df = pd.read_csv(path, low_memory=False)
    id_col = settings.get("id_col", "participant_id")
    time_col = settings.get("time_col", "session_id")
    outcomes = settings.get("y_cols", schema["outcomes"])
    required = [id_col, time_col] + outcomes + [settings.get(k, default) for k, default in [
        ("school_col", "ab_g_dyn__design_id__school"),
        ("site_col", "ab_g_dyn__design_site"), ("family_col", "ab_g_stc__design_id__fam")]]
    if paper_schema:
        required += schema["z_features"] + schema["demographic_columns"]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    if df.empty or df[id_col].isna().any():
        raise ValueError("The CSV must be nonempty and participant IDs must not be missing.")
    times = df[time_col]
    if settings.get("time_label_map"):
        times = times.map(settings["time_label_map"])
    times = pd.to_numeric(times, errors="coerce")
    max_time = settings.get("max_time", 10)
    if (times.isna() | ~np.isfinite(times) | (times % 1 != 0) | ~times.between(1, max_time)).any():
        raise ValueError(f"Sessions must map to integers 1–{max_time}; check time_label_map.")
    pairs = pd.DataFrame({"id": df[id_col], "time": times})
    if pairs.duplicated().any():
        raise ValueError("Duplicate participant/session rows; resolve these before preprocessing.")
    for name in outcomes + (["Substance_Ever"] if "Substance_Ever" in df else []):
        values = pd.to_numeric(df[name], errors="coerce")
        if ((df[name].notna() & values.isna()) | (values.notna() & ~values.isin([0, 1]))).any():
            raise ValueError(f"Outcome {name} must contain 0, 1 or a blank.")
    if "Substance_Ever" in df and set(schema["outcomes"]).issubset(df):
        composite = df[schema["outcomes"]].fillna(0).max(axis=1)
        if not df["Substance_Ever"].fillna(0).eq(composite).all():
            raise ValueError("Substance_Ever disagrees with the union of the three primary outcomes; omit it to derive it.")
    z_cols = settings.get("feature_cols")
    if z_cols is None:
        z_cols = [c for c in df if c.startswith(settings.get("feature_prefix", "Z"))]
    demo_cols = [c for c in df if c.startswith(settings.get("demo_prefix", "Demograph_"))]
    if not z_cols:
        raise ValueError("No Z feature columns detected.")
    for name in z_cols + demo_cols:
        values = pd.to_numeric(df[name], errors="coerce")
        if ((df[name].notna() & values.isna()) | (values.notna() & ~np.isfinite(values))).any():
            raise ValueError(f"Feature {name} contains nonnumeric or infinite values; use blanks for missingness.")
    warnings = []
    if paper_schema:
        if set(z_cols) != set(schema["z_features"]) or set(demo_cols) != set(schema["demographic_columns"]):
            raise ValueError("Detected feature set differs from the paper's 48 Z and 6 demographic columns.")
        if z_cols != schema["z_features"]:
            warnings.append("Z column order differs from retained runs; reorder for closer numerical reproduction.")
    missing_outcomes = int(df[outcomes].isna().sum().sum())
    if missing_outcomes:
        warnings.append(f"{missing_outcomes} missing outcome cells become zero before cumulative ever-use processing (retained protocol).")
    final_sessions = pairs.groupby("id")["time"].max()
    if (final_sessions < max_time).any():
        warnings.append("Some participants end before max_time; targets use each participant's latest session, while Task 2 slices a fixed session grid.")
    if df[z_cols].isna().mean().gt(settings.get("max_miss_frac", 0.8)).any():
        warnings.append("Some Z features exceed the initial missingness threshold and will be dropped.")
    report = {"rows": len(df), "participants": int(df[id_col].nunique()),
              "z_features": len(z_cols), "demographic_columns": len(demo_cols),
              "sessions": sorted(times.astype(int).unique().tolist()), "warnings": warnings}
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/config.yaml")
    parser.add_argument("--paper-schema", action="store_true", help="Require the published feature names, including their original spelling.")
    args = parser.parse_args()
    try:
        validate_input(args.data_path, yaml.safe_load(args.config.read_text()), args.paper_schema)
    except (ValueError, OSError) as error:
        sys.exit(f"ERROR: {error}")
