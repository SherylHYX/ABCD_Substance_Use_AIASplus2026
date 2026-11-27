# Study protocol and interpretation

This document describes the analysis used for the AIAS+ 2026 paper. It explains the prediction targets, preprocessing, graph construction, models and limits of interpretation.

## Targets, predictors and partitions

Task 1 predicts each participant's latest observed cumulative ever-use status using baseline inputs. Task 2 uses the fixed session grid's first `T-1` feature slices, with `T=10` in the study configuration. The loader uses each participant's latest recorded session for the target; it does not restrict participants to a substance-naive risk set or establish that predictors precede initiation. For participants whose final record is earlier than session 10, the fixed-grid input horizon requires particular care when interpreting temporal ordering.

The four endpoints are alcohol sipping, full-drink alcohol use, marijuana use and their union (`Substance_Ever`). Labels are made cumulative within participant. Missing primary outcome cells become zero before that cumulative operation. The composite endpoints overlap with the substance-specific outcomes.

Nominal participant partitions are 70% training, 15% validation and 15% test, with seeds 0, 10, 20, 30 and 40. Integer counts follow scikit-learn's splitting rules. Splitting is stratified on the first loaded primary outcome (alcohol sipping in the standard configuration). The full runner creates and reuses the same saved partitions across models and outcomes. Splits are by participant, without grouping by family, school or site.

## Missing-data processing

The initial Z-feature missingness screen uses the full table. Task 1 non-graph models additionally screen and fit FIML on training-participant baseline predictors. Task 1 GCNs use globally imputed baseline tensors. Task 2 uses globally completed multiwave tensors: within-participant forward/backward filling precedes per-wave FIML completion, and the final wave is removed **after** completion. Demographic columns are also forward/backward filled across the available sequence. Observed later demographic values are retained rather than forcibly replaced by baseline values. Subsequent scaling is fitted on training participants.

Backward filling can incorporate final-wave covariates into earlier predictors. Global imputation and screening use held-out predictor distributions. These choices can make performance optimistic and complicate comparisons between model families. They are retained to reproduce the reported analysis.

## Graphs and model keys

All graphs remove duplicate support and self-loops, add self-loops, and row-normalize binary support: `A_norm = D^-1 (A + I)`. Similarity graphs use raw prepared graph features before FIML, with missingness-aware comparisons. Graph construction and GNN message passing include all participants; supervised training losses use training labels. This is a transductive evaluation.

| Graph family | Keys | Construction |
| --- | --- | --- |
| Shared IDs | `school`, `site`, `fam`, `school_site`, `school_fam`, `site_fam`, `school_site_fam` | Shared-ID cliques and unions; missing later IDs are forward filled; family groups above 25 are excluded |
| Directed kNN | `knn_k5`, `knn_k10`, `knn_k20` | Per-row nearest neighbors using mean squared difference over jointly observed features |
| Symmetric kNN | `knn_sym_k5`, `knn_sym_k10`, `knn_sym_k20` | Symmetric union of directed neighbor support |
| Cosine | `cos_d005`, `cos_d01`, `cos_d05`, `cos_d1` | Top 0.5%, 1%, 5%, 10% of upper-triangle masked cosine-similarity pairs, mirrored |

Task 1 includes `ElasticNet`, `RandomForest`, `XGBoost`, `MLP`, and GCNs on `fam`, `school`, `knn_sym_k5`, `cos_d005`. Task 2 includes `LSTM`, `GRU`, `XGBoost-temporal`, 17 `TGCN_{graph}` methods, 17 `TGCN_one_graph_{graph}` methods and three stacks. `TGCN_one_graph_*` retains the temporal encoder but reuses the baseline adjacency at every predictor timestep.

Neural training uses Adam, learning rate 0.001, weight decay 0.0001, up to 1,000 epochs, patience 200, class-weighted training BCE and best-validation-weight restoration. Several architecture and optimizer values are fixed inside `experiments/substance_onset.py`; changing similarly named YAML fields does not necessarily change them. Keep the supplied configuration for reproduction. The graph encoders use two layers, hidden dimension 64 and dropout 0.1; the MLP uses 256/128 hidden units and dropout 0.2. See the source functions for each method's exact hyperparameters.

**Model naming note:** `_run_elasticnet` passes `l1_ratios=[0, 0.5, 1]` to `LogisticRegressionCV` but does not set `penalty="elasticnet"`. In the pinned scikit-learn version, the default penalty is L2 and the L1 ratios are ignored. The `ElasticNet` label follows the paper; the executable behavior is L2-regularized logistic regression. These results should not be interpreted as validation of elastic-net mixing. Correcting the penalty would define a different experiment and require retraining.

## Stacking

The graph score inputs are dynamic family, symmetric kNN5 and 0.5% cosine T-GCN risk scores. The temporal XGBoost base model is fitted on training participants. Score-logit and score-XGB meta-learners fit four risk scores on validation participants and evaluate on test participants. This validation set also selected T-GCN checkpoints; there are no cross-validated out-of-fold scores. Augmented XGBoost appends the three T-GCN scores to the flattened raw temporal input and fits on training participants, so its train-node graph scores are in-sample.

## Metrics, importance and table mapping

`auc_roc` is ROC AUC. `auc_pr` is scikit-learn **average precision**, rather than a trapezoidal PR-curve integral. Balanced accuracy and macro F1 use a probability threshold of 0.5. Table statistics use arithmetic means and sample standard deviations across the five seeds (`ddof=1`); a one-seed pilot reports zero SD. Table 4 reports means only.

| Paper table | Export |
| --- | --- |
| 1 | Task 1 AUC-ROC, eight displayed methods |
| 2 | Task 2 AUC-ROC, baselines, all 17 dynamic graphs and three stacks |
| 3 | Task 2 average precision, baselines, four representative graphs and three stacks |
| 4 | Mean AUC-ROC and average precision for four baseline-fixed/dynamic graph pairs |
| 5 | Leading feature and domain importance from Task 1 and Task 2 XGBoost |

XGBoost importance uses mean absolute test-set SHAP values; graph-model importance uses gradient magnitude multiplied by input magnitude over test participants and, for T-GCN, timesteps. Seed-averaged feature importance is averaged within automatic feature-name groups for domain summaries. Prefix matching is case-sensitive: lowercase `Zpeer_*` features belong to the `Other` group used in the paper. Importance scales differ across models and are not causal effects. `t0` is session 1; `t8` is session 9.

The descriptive comparisons do not establish significance, calibration, subgroup equity, prospective information availability, or generalization to new participants, families, schools or sites. The paper discusses these limits; reproduction should carry them forward.
