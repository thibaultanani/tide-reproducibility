"""Method and learner identifiers used in the paper and result tables."""

LEARNERS = {
    "GNB": "gaussian_nb",
    "OLS": "ridge_classifier_balanced_alpha0",
    "NC": "nearest_centroid",
    "DT": "decision_tree_balanced_regularized",
}
TIDE = "tide_gamma0"
MAIN = {
    "all": "All features",
    "anova": "ANOVA",
    "mrmr": "mRMR",
    "multisurf": "MultiSURF",
    "lasso_logistic_l1": "L1 Logistic",
    "random_forest_importance": "RF importance",
    "sfs": "SFS",
    "sffs": "SFFS",
    "sbs": "SBS",
    "sbfs": "SBFS",
    "random_search": "Random search",
    "local_search_restarts": "Local search",
    "genetic_algorithm": "GA",
    "nsga2": "NSGA-II",
    "de_rand1_bin": "DE/rand/1/bin",
    "de_pbest1_bin": "DE/pbest/1/bin",
    "de_best1_bin": "DE/best/1/bin",
    "dbde_peng2016": "DBDE",
    "binary_jade_pereira2019": "Binary JADE",
    TIDE: "TiDE",
}
ABLATIONS = {
    "tide_gamma0_anova_only": "TiDE-ANOVA",
    "tide_gamma0_no_anchors": "TiDE-RI",
    "tide_gamma0_xor": "TiDE-XOR",
    "tide_gamma0_fixed_tournament20": "TiDE-FT",
    "tide_gamma0_uniform_crossover": "TiDE-FCR",
    "tide_gamma0_no_entropy_restart": "TiDE-NR",
}
METHODS = MAIN | ABLATIONS
TASK_KEYS = ["dataset", "learner_label", "repeat", "method"]
