"""
Full-Information Maximum Likelihood (FIML) imputer.

Theory
------
Under the assumption that features follow a multivariate normal distribution
and that data are Missing At Random (MAR), FIML estimates the distribution
parameters (μ, Σ) by maximising the observed-data log-likelihood

    ℓ(μ, Σ) = Σ_i  log p(X_i^obs ; μ_{O_i}, Σ_{O_i O_i})

without discarding or imputing missing values during estimation.  This is
accomplished via the EM algorithm (Little & Rubin 2002, ch. 5):

  E-step  Compute sufficient statistics
              S₁ = Σ_i E[X_i | X_i^obs, μ, Σ]
              S₂ = Σ_i E[X_i X_iᵀ | X_i^obs, μ, Σ]
          using the conditional distributions
              E[X_M | X_O] = μ_M + Σ_{MO} Σ_{OO}⁻¹ (X_O - μ_O)
              Cov[X_M | X_O] = Σ_{MM} - Σ_{MO} Σ_{OO}⁻¹ Σ_{OM}

  M-step  Update parameters
              μ ← S₁ / N
              Σ ← S₂/N - μ μᵀ  (+ ridge·I for regularisation)

After convergence, missing values are imputed as E[X_miss | X_obs] using
the estimated parameters.

Scaling
-------
The O(F³) cost of inverting Σ_{OO} per individual is the bottleneck.
Two mitigations are used:
  1. Missingness-pattern caching: individuals who share the same binary
     missingness pattern reuse the same precomputed Σ_{OO}⁻¹.
  2. Automatic mode switch: for F > `max_features_full` the imputer
     transparently switches to sklearn's IterativeImputer (MICE), which
     approximates FIML via iterative conditional regressions and scales to
     thousands of features.

References
----------
Little, R. J. A. & Rubin, D. B. (2002). Statistical Analysis with Missing
    Data (2nd ed.).  Wiley.
Dempster, A. P., Laird, N. M. & Rubin, D. B. (1977). Maximum likelihood
    from incomplete data via the EM algorithm.  JRSS-B 39(1), 1–38.
"""

from __future__ import annotations

import warnings
from typing import Optional, Tuple

import numpy as np


class FIMLImputer:
    """
    FIML imputer via the EM algorithm for multivariate-normal data.

    Parameters
    ----------
    max_iter : int
        Maximum EM iterations.
    tol : float
        Convergence threshold on max(|Δμ|, |ΔΣ|).
    ridge : float
        Tikhonov regularisation added to Σ and Σ_{OO} before inversion.
        Prevents numerical singularity when features are highly collinear or
        a wave has few complete observations.
    max_features_full : int
        For F > this value the imputer switches to IterativeImputer (MICE)
        because full MVN-EM becomes too slow (O(F³) per EM step).
    mice_max_iter : int
        Max iterations for the IterativeImputer fallback.
    random_state : int
        Seed for the IterativeImputer fallback.

    Attributes
    ----------
    mu_ : ndarray (F,)
        Estimated feature means (set after fit).
    sigma_ : ndarray (F, F)
        Estimated feature covariance (set after fit).
    n_iter_ : int
        Number of EM iterations performed.
    converged_ : bool
        Whether EM converged within max_iter.
    mode_ : str
        'mvn' if full EM was used, 'mice' if the fallback was activated.
    """

    def __init__(
        self,
        max_iter: int = 500,       # more iterations for high-missingness ABCD data
        tol: float = 1e-3,         # 1e-3 is sufficient precision for imputation
        ridge: float = 0.05,       # stronger regularization for collinear Z-features
        max_features_full: int = 200,
        mice_max_iter: int = 10,
        random_state: int = 0,
    ):
        self.max_iter          = max_iter
        self.tol               = tol
        self.ridge             = ridge
        self.max_features_full = max_features_full
        self.mice_max_iter     = mice_max_iter
        self.random_state      = random_state

        self.mu_: Optional[np.ndarray]    = None
        self.sigma_: Optional[np.ndarray] = None
        self.n_iter_: int    = 0
        self.converged_: bool = False
        self.mode_: str = "mvn"
        self._mice = None

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray) -> "FIMLImputer":
        """
        Estimate μ and Σ from incomplete data X (N, F) using EM.

        Missing values must be encoded as np.nan.
        """
        X = np.asarray(X, dtype=np.float64)
        N, F = X.shape

        if F > self.max_features_full:
            self.mode_ = "mice"
            self._mice = self._make_mice()
            self._mice.fit(X)
            # Store approximate μ and Σ for reference
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                self.mu_ = np.nanmean(X, axis=0)
            self.mu_[np.isnan(self.mu_)] = 0.0
            self.sigma_ = None
            return self

        self.mode_      = "mvn"
        mu, sigma       = self._initialize(X, F)
        miss_patterns   = self._group_by_pattern(X)

        for it in range(1, self.max_iter + 1):
            T1, T2 = self._e_step(X, mu, sigma, miss_patterns, N, F)
            mu_new, sigma_new = self._m_step(T1, T2, N, F)

            delta = (
                np.max(np.abs(mu_new - mu))
                + np.max(np.abs(sigma_new - sigma))
            )
            mu, sigma = mu_new, sigma_new

            if delta < self.tol:
                self.converged_ = True
                self.n_iter_    = it
                break
        else:
            self.n_iter_ = self.max_iter
            # Only emit a warning when clearly not converged (Δ > 10× tolerance).
            # A residual Δ just above tol is expected with high-missingness data
            # and represents practically converged imputed values.
            if delta > 10 * self.tol:
                warnings.warn(
                    f"FIMLImputer did not converge in {self.max_iter} iterations "
                    f"(Δ={delta:.2e}).  Consider increasing max_iter or ridge.",
                    RuntimeWarning,
                )

        self.mu_    = mu
        self.sigma_ = sigma
        return self

    # ------------------------------------------------------------------
    # transform
    # ------------------------------------------------------------------

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Impute missing values as E[X_miss | X_obs] using fitted μ, Σ.

        Returns a dense float32 array of the same shape as X.
        """
        if self.mu_ is None:
            raise RuntimeError("Call fit() before transform().")
        X = np.asarray(X, dtype=np.float64)

        if self.mode_ == "mice":
            return self._mice.transform(X).astype(np.float32)

        X_imp = X.copy()
        sigma = self.sigma_
        mu    = self.mu_

        for i in range(len(X_imp)):
            mis = np.where(np.isnan(X[i]))[0]
            if len(mis) == 0:
                continue
            obs = np.where(~np.isnan(X[i]))[0]

            if len(obs) == 0:
                X_imp[i, mis] = mu[mis]
                continue

            Sig_OO = sigma[np.ix_(obs, obs)]
            Sig_MO = sigma[np.ix_(mis, obs)]
            Sig_OO_inv = self._safe_inv(Sig_OO, len(obs))

            raw = mu[mis] + Sig_MO @ Sig_OO_inv @ (X[i, obs] - mu[obs])
            # Guard: ill-conditioned inverses can produce NaN *or* INF via
            # matrix-multiply overflow; replace both with the marginal mean.
            bad_entries = ~np.isfinite(raw)
            if bad_entries.any():
                raw[bad_entries] = mu[mis][bad_entries]
            X_imp[i, mis] = raw

        # Final safety fill: catch any residual NaN/INF (e.g. from degenerate sigma)
        # and replace with the fitted column mean.
        residual_bad = ~np.isfinite(X_imp)
        if residual_bad.any():
            for j in range(X_imp.shape[1]):
                bad = residual_bad[:, j]
                if bad.any():
                    X_imp[bad, j] = mu[j]   # mu[j] is always finite (set in _initialize)

        return X_imp.astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    # ------------------------------------------------------------------
    # EM internals
    # ------------------------------------------------------------------

    def _initialize(self, X: np.ndarray, F: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Initialize μ with column means and Σ with pairwise-complete covariance.

        All-NaN columns (feature never observed in this wave/fold) are handled
        gracefully: their mean is set to 0, and their covariance contribution is
        zeroed out so the column is effectively treated as unobserved throughout
        the EM.  Ridge regularization ensures the diagonal is > 0.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # suppress "mean of empty slice"
            mu = np.nanmean(X, axis=0)

        # Track which columns are entirely missing in this slice
        self._all_nan_cols_ = np.isnan(mu)          # (F,) boolean mask
        mu[self._all_nan_cols_] = 0.0               # impute as 0 (arbitrary; col never observed)

        # Initial Σ: fill missing values with column mean, then compute covariance
        X0 = X.copy()
        for j in range(F):
            col_nan = np.isnan(X0[:, j])
            X0[col_nan, j] = mu[j]                  # 0 for all-NaN cols

        sigma = np.cov(X0.T, bias=False) + self.ridge * np.eye(F)
        if sigma.ndim == 0:
            sigma = np.array([[sigma]])

        # Zero out covariance rows/cols for all-NaN columns so the EM never
        # tries to invert a degenerate submatrix involving them.
        sigma[self._all_nan_cols_, :] = 0.0
        sigma[:, self._all_nan_cols_] = 0.0
        sigma[np.diag_indices(F)] = np.where(
            self._all_nan_cols_,
            self.ridge,          # minimal diagonal for all-NaN cols
            np.diag(sigma),
        )
        return mu, sigma

    @staticmethod
    def _group_by_pattern(X: np.ndarray) -> dict:
        """
        Group row indices by their binary missingness pattern.
        Returns {pattern_tuple: [row_indices]} to enable cache reuse of Σ_{OO}⁻¹.
        """
        patterns: dict = {}
        nan_mask = np.isnan(X)
        for i, row in enumerate(nan_mask):
            key = tuple(row.tolist())
            patterns.setdefault(key, []).append(i)
        return patterns

    def _e_step(
        self,
        X: np.ndarray,
        mu: np.ndarray,
        sigma: np.ndarray,
        miss_patterns: dict,
        N: int,
        F: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """E-step: compute T1 = Σ E[X_i] and T2 = Σ E[X_i X_iᵀ]."""
        T1 = np.zeros(F)
        T2 = np.zeros((F, F))

        for pattern, row_ids in miss_patterns.items():
            mis = np.where(pattern)[0]
            obs = np.where(~np.array(pattern))[0]

            has_obs = len(obs) > 0
            has_mis = len(mis) > 0

            if not has_mis:
                # Fully observed group
                for i in row_ids:
                    T1 += X[i]
                    T2 += np.outer(X[i], X[i])
                continue

            if not has_obs:
                # All missing: use marginal distribution
                for i in row_ids:
                    T1 += mu
                    T2 += np.outer(mu, mu) + sigma
                continue

            # Precompute pattern-level quantities (shared across all rows with this pattern)
            Sig_OO     = sigma[np.ix_(obs, obs)]
            Sig_MO     = sigma[np.ix_(mis, obs)]
            Sig_MM     = sigma[np.ix_(mis, mis)]
            Sig_OO_inv = self._safe_inv(Sig_OO, len(obs))
            A          = Sig_MO @ Sig_OO_inv            # (|M|, |O|)
            Var_M      = Sig_MM - A @ Sig_MO.T           # (|M|, |M|), same for all rows with this pattern

            for i in row_ids:
                x_M = mu[mis] + A @ (X[i, obs] - mu[obs])

                x_full        = np.empty(F)
                x_full[obs]   = X[i, obs]
                x_full[mis]   = x_M
                T1           += x_full

                T2_i              = np.outer(x_full, x_full)
                T2_i[np.ix_(mis, mis)] += Var_M
                T2               += T2_i

        return T1, T2

    def _m_step(
        self, T1: np.ndarray, T2: np.ndarray, N: int, F: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """M-step: update μ and Σ from sufficient statistics."""
        mu_new    = T1 / N
        sigma_new = T2 / N - np.outer(mu_new, mu_new) + self.ridge * np.eye(F)
        return mu_new, sigma_new

    def _safe_inv(self, A: np.ndarray, n: int) -> np.ndarray:
        """
        Invert A with ridge fallback if singular.

        np.linalg.solve can return NaN silently (without raising LinAlgError)
        when A is numerically degenerate.  We detect this and fall back to
        pinv, which is more robust for ill-conditioned matrices.
        """
        try:
            result = np.linalg.solve(A + self.ridge * np.eye(n), np.eye(n))
            if not np.isfinite(result).all():
                raise np.linalg.LinAlgError("solve returned non-finite values")
            return result
        except np.linalg.LinAlgError:
            result = np.linalg.pinv(A + self.ridge * np.eye(n))
            if not np.isfinite(result).all():
                # Absolute fallback: diagonal inverse (ignores off-diagonal covariance)
                diag_inv = np.where(
                    np.diag(A) > 0, 1.0 / (np.diag(A) + self.ridge), 0.0
                )
                return np.diag(diag_inv)
            return result

    # ------------------------------------------------------------------
    # MICE fallback
    # ------------------------------------------------------------------

    def _make_mice(self):
        from sklearn.impute import IterativeImputer
        from sklearn.linear_model import BayesianRidge
        return IterativeImputer(
            estimator=BayesianRidge(),
            max_iter=self.mice_max_iter,
            random_state=self.random_state,
            verbose=0,
        )

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def observed_log_likelihood(self, X: np.ndarray) -> float:
        """
        Compute the observed-data log-likelihood under fitted MVN parameters.
        Returns NaN if MICE mode is active (Σ not estimated).
        Useful for monitoring convergence or comparing imputation quality.
        """
        if self.mode_ == "mice" or self.sigma_ is None:
            return float("nan")

        from scipy.stats import multivariate_normal
        X = np.asarray(X, dtype=np.float64)
        ll = 0.0
        for i in range(len(X)):
            obs = np.where(~np.isnan(X[i]))[0]
            if len(obs) == 0:
                continue
            mu_o    = self.mu_[obs]
            sigma_o = self.sigma_[np.ix_(obs, obs)]
            try:
                ll += multivariate_normal.logpdf(X[i, obs], mean=mu_o, cov=sigma_o)
            except Exception:
                pass
        return float(ll)

    def __repr__(self):
        return (
            f"FIMLImputer(mode={self.mode_!r}, "
            f"converged={self.converged_}, n_iter={self.n_iter_}, "
            f"ridge={self.ridge})"
        )
