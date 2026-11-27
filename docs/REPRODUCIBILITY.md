# Reproducibility and validation

The repository supports table verification without restricted data, end-to-end synthetic execution, and model training with the prepared study table. These workflows provide different levels of reproducibility.

## Paper tables and aggregate results

`reference_results/` contains 960 per-model aggregate JSON files across five seeds, both tasks and four outcomes. [reference_checksums.json](reference_checksums.json) records every file. [Artifact metadata](provenance.json) records the study citation, reference-result inventory and synthetic fixture checksum. The paper's reference results are separate from new model-training outputs.

`python scripts/export_paper_tables.py --verify-paper` regenerates Tables 1–5 and checks 236 entries against values independently extracted or transcribed from the paper. Each Table 1–3 entry checks its mean and sample SD; Table 4 checks means; Table 5 checks leading domain/feature names and rounded values. [paper_expected.json](paper_expected.json) contains these independent expected values. The exporter requires only Python's standard library.

## Training reproducibility

Use the prepared study table described in [DATA.md](DATA.md), the default [configuration](../configs/config.yaml), and the pinned dependencies. [PROTOCOL.md](PROTOCOL.md) documents the exact analysis choices, model labels and interpretation limits.

The runner records input content hashes, effective configuration, Python/package versions and source hashes in a local run manifest. An existing output directory cannot be reused with changed inputs, configuration, source code or recorded package versions. Preprocessing caches use configuration-specific names, source metadata checks and atomic writes. Split caches verify the ordered participant roster. Keep the same command and output directory when resuming; use a new output directory for a different experiment. Run only one pipeline per output directory at a time.

These safeguards apply to `scripts/reproduce.py` and its shell wrapper. Lower-level entry points can be used independently, but bypass the runner's manifest checks. Generated caches, graph arrays, split indices, checkpoints, predictions and manifests must remain in the approved data environment.

The Linux CPU lock defines the validated environment. The full historical training environment was not recorded; retraining can produce numerical differences across library versions, devices and hardware. A newer ABCD release or independently reconstructed modeling table is not an equivalent input.

## Validation scope

Validation on November 27, 2026 confirmed:

- All **960** reference model files passed inventory and finite-metric checks.
- All **236** checked table entries matched the paper to its reported precision.
- A fresh CPU run completed preprocessing, all 17 graph constructions, both tasks, all three stackers, SHAP and gradient importance, summary generation, completeness checks and table export. Two outcomes and two seeds produced **192** valid per-model JSONs. All 17 static and 17 × 6 per-wave synthetic graphs were built.
- **14 targeted tests passed**, covering reference-file integrity, paper tables, sample SD, missing-seed failure, interrupted-result recovery, malformed inputs, preprocessing-cache invalidation, participant-roster changes, graph normalization and run-manifest protections.

The full synthetic workflow took approximately one minute on the validation host; runtime depends on hardware. It exercises executable behavior using artificial data and does not reproduce the paper's scientific estimates. Full training on the restricted study table and GPU execution were not included in this validation.

## Repeat the checks

```bash
python -m pytest -q
python scripts/check_results.py
python scripts/export_paper_tables.py --verify-paper
python scripts/reproduce.py --smoke-test --device cpu
```

GitHub Actions runs the tests, table verification and a one-seed synthetic CPU pipeline. Generated outputs remain under ignored `results/` directories.
