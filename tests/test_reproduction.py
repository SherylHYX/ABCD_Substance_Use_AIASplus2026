import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from data.abcd_loader import ABCDDataConfig, ABCDRealDataset, _preprocess_cache_path
from experiments.substance_onset import _load_or_create_splits, _load_model_result, _save_model_result
from check_results import check_results
from export_paper_tables import export, metric_stats
from validate_input import validate_input
import reproduce

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tiny_csv(tmp_path):
    rows = []
    for person in range(20):
        for session in range(1, 4):
            rows.append({"participant_id": f"synthetic_{person}", "session_id": session,
                         "AlcoholSips_Ever": int(person % 2 == 0),
                         "Alcohol_Ever": int(person % 3 == 0),
                         "Marijuana_Ever": int(person % 4 == 0),
                         "ab_g_dyn__design_id__school": f"school_{person // 5}",
                         "ab_g_dyn__design_site": "site_0",
                         "ab_g_stc__design_id__fam": f"family_{person // 2}",
                         "ZTest_a": person / 10, "ZTest_b": session / 10,
                         "Demograph_ChildSex": person % 2})
    path = tmp_path / "synthetic.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_reference_files_and_all_results():
    checksums = json.loads((ROOT / "docs/reference_checksums.json").read_text())
    assert len(checksums) == 960
    assert {str(p.relative_to(ROOT / "reference_results")) for p in (ROOT / "reference_results").glob("seed*/task*/*.json")} == set(checksums)
    for relative, expected in checksums.items():
        assert hashlib.sha256((ROOT / "reference_results" / relative).read_bytes()).hexdigest() == expected
    assert check_results(ROOT / "reference_results") == 960


def test_paper_tables(tmp_path):
    export(ROOT / "reference_results", tmp_path, verify=True)
    assert len(list(tmp_path.glob("table[1-5].csv"))) == 5


def test_sample_standard_deviation_and_missing_seed(tmp_path):
    for seed, value in [(0, 0.6), (10, 0.8)]:
        folder = tmp_path / f"seed{seed}" / "task1_Alcohol_Ever"
        folder.mkdir(parents=True)
        (folder / "XGBoost.json").write_text(json.dumps({"XGBoost/auc_roc": value}))
    mean, sd = metric_stats(tmp_path, 1, "Alcohol_Ever", "XGBoost", "auc_roc", [0, 10])
    assert mean == pytest.approx(0.7)
    assert sd == pytest.approx(0.1414213562)
    with pytest.raises(ValueError, match="Missing result"):
        metric_stats(tmp_path, 1, "Alcohol_Ever", "XGBoost", "auc_roc", [0, 10, 20])


def test_resume_recomputes_partial_or_nonfinite_result(tmp_path):
    folder = tmp_path / "seed0" / "task1_Alcohol_Ever"
    folder.mkdir(parents=True)
    path = folder / "XGBoost.json"
    for content in ['{"XGBoost/auc_roc":', '{"XGBoost/auc_roc": 0.7}',
                    '{"XGBoost/auc_roc": NaN}']:
        path.write_text(content)
        assert _load_model_result(str(tmp_path), 1, "Alcohol_Ever", 0, "XGBoost") is None
    result = {f"XGBoost/{key}": .7 for key in ["auc_roc", "auc_pr", "bal_acc", "f1_macro"]}
    _save_model_result(result, str(tmp_path), 1, "Alcohol_Ever", 0, "XGBoost")
    assert _load_model_result(str(tmp_path), 1, "Alcohol_Ever", 0, "XGBoost") == result
    assert not list(folder.glob("*.tmp"))


@pytest.mark.parametrize("problem", ["duplicate", "session", "outcome", "infinite", "missing_column"])
def test_rejects_malformed_input(tiny_csv, problem):
    df = pd.read_csv(tiny_csv)
    if problem == "duplicate":
        df = pd.concat([df, df.iloc[:1]], ignore_index=True)
    elif problem == "session":
        df["session_id"] = df["session_id"].astype(float)
        df.loc[0, "session_id"] = 1.5
    elif problem == "outcome":
        df.loc[0, "Alcohol_Ever"] = 2
    elif problem == "infinite":
        df.loc[0, "ZTest_a"] = np.inf
    else:
        df = df.drop(columns="ab_g_stc__design_id__fam")
    df.to_csv(tiny_csv, index=False)
    with pytest.raises(ValueError):
        validate_input(tiny_csv, {"abcd_data": {"max_time": 3}})


def test_prepared_schema_and_valid_synthetic_input(tiny_csv):
    report = validate_input(tiny_csv, {"abcd_data": {"max_time": 3}})
    assert report["participants"] == 20
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_input(tiny_csv, {"abcd_data": {"max_time": 3}}, paper_schema=True)


def test_cache_separates_configs_and_reloads(tiny_csv, tmp_path, monkeypatch):
    monkeypatch.setenv("ABCD_CACHE_DIR", str(tmp_path / "cache"))
    cfg = ABCDDataConfig(max_time=3, graph_method="none")
    first = ABCDRealDataset(str(tiny_csv), config=cfg)
    cache = Path(_preprocess_cache_path(str(tiny_csv), cfg))
    assert cache.is_file()
    with monkeypatch.context() as patch:
        patch.setattr(ABCDRealDataset, "_parse", lambda *_: pytest.fail("Fresh cache should load"))
        again = ABCDRealDataset(str(tiny_csv), config=cfg)
    assert torch.equal(first.X_temporal, again.X_temporal)
    cfg2 = ABCDDataConfig(max_time=2, graph_method="none")
    assert _preprocess_cache_path(str(tiny_csv), cfg2) != str(cache)
    second = ABCDRealDataset(str(tiny_csv), config=cfg2)
    assert second.n_timesteps == 2
    # A modified CSV must invalidate its old cache even with unchanged config.
    df = pd.read_csv(tiny_csv)
    df.loc[0, "ZTest_a"] = 99
    df.to_csv(tiny_csv, index=False)
    changed = ABCDRealDataset(str(tiny_csv), config=cfg)
    assert changed._X_raw[0, 0, 0] == 99


def test_split_cache_rejects_different_roster_with_same_size(tiny_csv, tmp_path):
    dataset = ABCDRealDataset(str(tiny_csv), config=ABCDDataConfig(max_time=3, graph_method="none"))
    first = _load_or_create_splits(dataset, 0, 0.7, 0.15, str(tmp_path))
    assert not (set(first[0]) & set(first[1]) or set(first[0]) & set(first[2]) or set(first[1]) & set(first[2]))
    dataset.individual_ids = [f"changed_{x}" for x in dataset.individual_ids]
    _load_or_create_splits(dataset, 0, 0.7, 0.15, str(tmp_path))
    path = next((tmp_path / "splits").glob("*.npz"))
    with np.load(path) as cache:
        expected = hashlib.sha256(json.dumps(dataset.individual_ids, separators=(",", ":")).encode()).hexdigest()
        assert cache["roster_sha256"].item() == expected


def test_graph_support_normalization_and_missingness():
    raw = np.array([[1, np.nan], [2, 1], [3, 2], [np.nan, 3]], dtype=np.float32)
    for graph in [ABCDRealDataset._build_knn_sym_adj(raw, 1), ABCDRealDataset._build_cosine_adj(raw, .5)]:
        assert np.allclose(np.asarray(graph.sum(axis=1)).ravel(), 1)
        assert np.all(graph.diagonal() > 0)
        support = graph > 0
        assert (support != support.T).nnz == 0


def test_run_refuses_mixed_config_and_reference_output(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(reproduce.platform, "platform", lambda: "test-platform")
    monkeypatch.setattr(reproduce.subprocess, "run", lambda cmd, **kwargs: calls.append(cmd))
    args = argparse.Namespace(config=ROOT / "configs/config.yaml", smoke_test=True,
                              data_path="/not-used/private.csv", seed=0, n_epochs=1,
                              device="cpu", output_dir=tmp_path / "run", dry_run=False,
                              skip_preprocess=False, skip_graphs=False)
    reproduce.run(args)
    assert len(calls) == 7
    args.n_epochs = 2
    with pytest.raises(ValueError, match="changed"):
        reproduce.run(args)
    assert len(calls) == 7
    args.output_dir = ROOT / "reference_results"
    with pytest.raises(ValueError, match="outside reference_results"):
        reproduce.run(args)
