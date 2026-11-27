"""
Sklearn-based baseline models for Aim 1 cross-sectional and temporal prediction.

Each class exposes a common interface:
    fit(X, y)          → self
    predict(X)         → np.ndarray (probabilities for regression; class labels for clf)
    predict_proba(X)   → np.ndarray in [0, 1]
    feature_importance → np.ndarray (F,) or None
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge, Lasso, LassoCV
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from typing import Optional


class RidgePredictor:
    """L2-regularized linear regression — baseline feature-importance via coefficients."""

    def __init__(self, alpha: float = 1.0):
        self.model = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge",  Ridge(alpha=alpha)),
        ])
        self.feature_importance: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        coefs = self.model.named_steps["ridge"].coef_
        self.feature_importance = np.abs(coefs)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        raw = self.model.predict(X)
        return np.clip(raw, 0.0, 1.0)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.predict(X)


class LassoPredictor:
    """
    L1-regularized regression.  Sparse coefficients double as a feature selector —
    non-zero weights indicate the most predictive risk/protective factors.
    """

    def __init__(self, alpha: Optional[float] = None, cv: int = 5):
        self._alpha = alpha
        self._cv    = cv
        self.model: Optional[Pipeline] = None
        self.feature_importance: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        scaler = StandardScaler()
        X_s    = scaler.fit_transform(X)

        if self._alpha is None:
            lasso = LassoCV(cv=self._cv, max_iter=5000, n_jobs=-1)
        else:
            lasso = Lasso(alpha=self._alpha, max_iter=5000)

        lasso.fit(X_s, y)

        self.model = Pipeline([("scaler", scaler), ("lasso", lasso)])
        self.feature_importance = np.abs(lasso.coef_)
        self.alpha_             = getattr(lasso, "alpha_", self._alpha)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        raw = self.model.predict(X)
        return np.clip(raw, 0.0, 1.0)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.predict(X)

    @property
    def n_nonzero(self) -> int:
        return int((self.feature_importance > 1e-8).sum())


class PCAPredictor:
    """
    PCA dimensionality reduction followed by Ridge regression.
    Useful for visualising the latent structure driving substance-use risk.
    """

    def __init__(self, n_components: int = 20, alpha: float = 1.0):
        self.model = Pipeline([
            ("scaler",  StandardScaler()),
            ("pca",     PCA(n_components=n_components)),
            ("ridge",   Ridge(alpha=alpha)),
        ])
        self.n_components = n_components
        self.explained_variance_ratio_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None         # (n_comp, F)
        self.feature_importance: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        pca   = self.model.named_steps["pca"]
        ridge = self.model.named_steps["ridge"]
        self.explained_variance_ratio_ = pca.explained_variance_ratio_
        self.components_               = pca.components_        # (n_comp, F)
        # Feature importance: weighted sum of PCA loadings by regression coefficients
        self.feature_importance = np.abs(ridge.coef_ @ self.components_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        raw = self.model.predict(X)
        return np.clip(raw, 0.0, 1.0)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.predict(X)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Return PCA embeddings (N, n_components)."""
        scaler = self.model.named_steps["scaler"]
        pca    = self.model.named_steps["pca"]
        return pca.transform(scaler.transform(X))


class RandomForestPredictor:
    """
    Random Forest regressor / classifier as a non-linear baseline.
    Provides Gini-based feature importance for comparison with linear models.
    """

    def __init__(self, n_estimators: int = 200, task: str = "regression", seed: int = 42):
        assert task in ("regression", "classification")
        self._task = task
        cls = RandomForestRegressor if task == "regression" else RandomForestClassifier
        self.model = cls(
            n_estimators=n_estimators,
            max_depth=10,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=seed,
        )
        self.scaler = StandardScaler()
        self.feature_importance: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        X_s = self.scaler.fit_transform(X)
        self.model.fit(X_s, y)
        self.feature_importance = self.model.feature_importances_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(self.scaler.transform(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_s = self.scaler.transform(X)
        if self._task == "regression":
            return np.clip(self.model.predict(X_s), 0.0, 1.0)
        return self.model.predict_proba(X_s)[:, 1]
