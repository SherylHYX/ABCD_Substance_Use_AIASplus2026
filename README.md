# Longitudinal and Graph-Augmented Prediction of Adolescent Substance Use Onset in the ABCD Study

Reproduction code for the AIAS+ 2026 paper by **Yixuan He, Jinni Su, and Yun Kang**.

This repository supports three workflows:

| Workflow | Data needed | Command |
| --- | --- | --- |
| Recreate and verify Tables 1–5 | Included aggregate results | `python scripts/export_paper_tables.py --verify-paper` |
| Exercise the full pipeline on synthetic data | Included synthetic CSV | `python scripts/reproduce.py --smoke-test --device cpu` |
| Retrain the paper models | Authorized access to the prepared study CSV | `python scripts/reproduce.py --data-path /secure/prepared.csv --device cuda` |

**Data prerequisite:** training requires authorized access to the prepared longitudinal modeling table used in the study. Raw ABCD downloads must first be transformed into that format. This release does not include the raw-variable mapping, visit mapping, cohort-selection script, or standardization recipe, so ABCD access alone is insufficient to reconstruct the exact study input. See [data access and input format](docs/DATA.md) and the [62-column schema](docs/input_schema.json).

The published analysis uses global imputation, backward filling and transductive graph access. “Onset” means cumulative ever-use status at the final assessment; earlier initiators are included. See [protocol and limitations](docs/PROTOCOL.md). The model labeled `ElasticNet` in the paper uses an L2 penalty in this implementation; see the protocol notes for details.

## Installation

Use **Python 3.12** in a fresh environment. The following installs the exact Linux CPU environment used for validation, including test dependencies:

```bash
git clone https://github.com/SherylHYX/ABCD_Substance_Use_AIASplus2026.git
cd ABCD_Substance_Use_AIASplus2026
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu-lock.txt
```

For GPU training, create a separate environment, install a compatible PyTorch 2.5.1 build for your system, and then install the pinned analysis dependencies:

```bash
# Example for a system compatible with the CUDA 12.1 PyTorch wheel:
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-dev.txt
```

`requirements.txt` pins direct analysis dependencies; `requirements-cpu-lock.txt` additionally pins transitive packages for Linux x86_64. These define the validated execution environment. Exact numerical identity with the paper's training runs is not guaranteed across environments and hardware.

## Verify the paper without restricted data

The exporter uses only Python's standard library; the scientific dependencies are unnecessary for this step:

```bash
python scripts/export_paper_tables.py --verify-paper
```

This regenerates CSV and Markdown versions of Tables 1–5 in `results/paper_tables/` and checks **236 rounded entries** against values independently extracted or transcribed from the paper. Means and **sample standard deviations** (`ddof=1`) match the paper. Table 4 reports means only. Table 5 preserves the source feature names and domain grouping.

Browse the checked tables directly: [Table 1](docs/tables/table1.md), [Table 2](docs/tables/table2.md), [Table 3](docs/tables/table3.md), [Table 4](docs/tables/table4.md), [Table 5](docs/tables/table5.md).

The **960 per-model aggregate JSONs** in `reference_results/` are kept separate from new training outputs. They contain metrics and feature-importance summaries. Graphs, split indices, participant predictions, raw data and trained checkpoints are excluded. [Checksums](docs/reference_checksums.json) record the reference files.

## Run the synthetic workflow

```bash
python scripts/reproduce.py --smoke-test --device cpu
python -m pytest -q
```

The synthetic workflow uses 200 artificial participants, six sessions, three training epochs, two outcomes and seeds 0 and 42. It runs preprocessing, all 17 graph constructions, both tasks, dynamic and baseline-fixed T-GCNs, all three stackers, SHAP/gradient importance, summary generation and table export. It validates **192 model results**. Synthetic performance does not reproduce the study's scientific results.

For a shorter one-seed check:

```bash
python scripts/reproduce.py --smoke-test --device cpu --seed 0 \
  --output-dir results/smoke_seed0
```

The synthetic test always selects the included artificial CSV, even if `DATA_PATH` is set. CI runs the tests, table verification and a one-seed CPU workflow on GitHub Actions.

## Retrain with the prepared data

Keep the prepared CSV in your approved data environment. Validate it before starting a long run:

```bash
python scripts/validate_input.py \
  --data-path /secure/prepared.csv --paper-schema

python scripts/reproduce.py \
  --data-path /secure/prepared.csv \
  --device cuda \
  --output-dir results/study_run
```

Use `--device cpu` when a GPU is unavailable. `--device auto` is the default and selects CUDA when available. To select a GPU, set `CUDA_VISIBLE_DEVICES` before running the command. The runner executes stages sequentially and shares participant splits across all models and outcomes; it needs one selected device. The paper's experiments used a node with two A100 GPUs, 48 CPU cores and 503 GB RAM. Full-data pairwise graph construction can require substantial memory; this repository does not establish a minimum hardware requirement or a full-run time estimate.

The default configuration runs seeds **0, 10, 20, 30, 40**, four outcomes and both tasks. It produces 960 model results: 8 Task 1 methods and 40 Task 2 methods per outcome/seed, including baseline-fixed graph ablations and stacks. A full run includes 1,000 maximum neural epochs with early stopping. A pilot can override the seed and epoch budget:

```bash
python scripts/reproduce.py --data-path /secure/prepared.csv \
  --device cpu --seed 0 --n-epochs 3 --output-dir results/study_pilot
```

`DATA_PATH` can replace `--data-path`. `--config` selects a configuration file. `--dry-run` prints the resolved configuration and commands without writing outputs or training. `bash run_parallel.sh ...` is a shell entry point to the same sequential runner.

## Outputs and resuming

```text
results/study_run/
  run_manifest.json             # input/code hashes, config and package versions
  resolved_config.yaml
  cache/                        # participant-level preprocessing tensors
  graphs/                       # static and per-wave adjacency matrices
  splits/                       # shared participant partitions
  seed0/task1_AlcoholSips_Ever/   # per-model JSONs and GNN checkpoints
  seed0/task2_AlcoholSips_Ever/   # also includes stack prediction sidecars
  ...
  summary.txt
  summary_results.docx
  feature_importance_task*.json
  tgcn_xgboost_stack_summary.csv
  paper_tables/                 # Tables 1–5, CSV/Markdown and importance JSON
```

Repeat the **same command** to resume an interrupted run. Existing valid per-model results and graphs are reused. The runner refuses to mix an existing run with changed data, configuration, source code or recorded package versions. Use a new output directory for those changes. Keep all intermediate artifacts and manifests inside the approved data environment; `.gitignore` excludes generated results and common participant-data formats.

To regenerate tables from a completed retraining run:

```bash
python scripts/export_paper_tables.py \
  --results-dir results/study_run --output-dir results/study_run/paper_tables
```

Use `--seeds` and `--outcomes` when exporting a pilot or synthetic run. `--verify-paper` is intended for the included reference results; new training runs can differ numerically. Lower-level entry points are available in `main.py`, `preprocess.py`, and `experiments/`; the manifest safeguards apply to `scripts/reproduce.py` and its shell wrapper.
