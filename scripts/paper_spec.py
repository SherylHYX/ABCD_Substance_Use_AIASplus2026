"""Paper experiment inventory. Standard library only."""

SEEDS = [0, 10, 20, 30, 40]
OUTCOMES = ["AlcoholSips_Ever", "Alcohol_Ever", "Marijuana_Ever", "Substance_Ever"]
OUTCOME_LABELS = ["Alcohol sips", "Alcohol", "Marijuana", "Composite"]
GRAPHS = [
    "school", "site", "fam", "school_site", "school_fam", "site_fam", "school_site_fam",
    "knn_k5", "knn_k10", "knn_k20", "knn_sym_k5", "knn_sym_k10", "knn_sym_k20",
    "cos_d005", "cos_d01", "cos_d05", "cos_d1",
]
PRIMARY_GRAPHS = ["fam", "school", "knn_sym_k5", "cos_d005"]
STACK_SUFFIX = "fam_knn_sym_k5_cos_d005"
STACKS = [f"XGBoost_TGCN_{kind}_{STACK_SUFFIX}"
          for kind in ["score_logit", "score_xgb", "augmented"]]
TASK1 = ["ElasticNet", "RandomForest", "XGBoost", "MLP"] + [f"GCN_{g}" for g in PRIMARY_GRAPHS]
TASK2 = ["LSTM", "GRU", "XGBoost-temporal"] + [f"TGCN_{g}" for g in GRAPHS] + STACKS
TASK2_ALL = TASK2 + [f"TGCN_one_graph_{g}" for g in GRAPHS]
METRICS = ["auc_roc", "auc_pr", "bal_acc", "f1_macro"]


def expected_models(task):
    return TASK1 if task == 1 else TASK2_ALL
