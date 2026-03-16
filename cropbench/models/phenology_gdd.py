"""
Simple GDD (Growing Degree Day) baseline for phenology.

This model uses NLopt to optimize the base temperature and threshold parameters.

Intended for preprocessed daily phenology time series where one feature is
temperature.
"""

from __future__ import annotations
from typing import List, Union
import numpy as np
import nlopt
from loguru import logger


class PhenologyGDDBaseline:
    """
    Growing Degree Day (GDD) baseline optimized via NLopt.
    Implements a Global-to-Local (GN_DIRECT -> LN_COBYLA) search strategy
    and supports a thermal ceiling (t_upper).
    """

    def __init__(self, temp_feature_index: int = 0, ix_start: int = 105, **kwargs):
        """
        Args:
            temp_feature_index: Index of temperature in the feature dimension.
            ix_start: The index (day) to start GDD accumulation.
        """
        self.temp_feature_index = temp_feature_index
        self.ix_start = ix_start

        # Parameters to be learned during fit()
        self.base_temp = None
        self.threshold = None
        self.t_upper = None

        logger.debug("Initialized GDD Baseline (start_index={})", ix_start)

    def _get_temp_series(
        self, X: Union[np.ndarray, List[np.ndarray]]
    ) -> List[np.ndarray]:
        """Extracts 1D temperature series from varied input formats."""
        temp_series = []
        for x in X:
            x_np = np.asarray(x, dtype=np.float32)
            if x_np.ndim == 2:
                x_np = x_np[:, self.temp_feature_index]
            temp_series.append(x_np)
        return temp_series

    def _calc_prediction(
        self, temps: np.ndarray, b_temp: float, thresh: float, t_up: float
    ) -> float:
        """
        Core phenology logic:
        1. Slices from ix_start.
        2. Clips to t_upper.
        3. Subtracts b_temp and clips to 0.
        4. Calculates cumulative sum.
        5. Returns the first index where threshold is met.
        """
        # Slice to the start of the growing season
        ts = temps[self.ix_start :]

        # Apply thermal ceiling (t_upper) and base temperature (t_base)
        us = np.clip(ts, a_min=None, a_max=t_up)
        us = np.maximum(us - b_temp, 0.0)

        # Cumulative Heat Accumulation
        uscs = np.cumsum(us)

        # Vectorized threshold detection
        req = np.where(uscs >= thresh, 1, 0)
        ix = (1 - req).sum()

        return float(ix + self.ix_start)

    def fit(
        self, X: Union[np.ndarray, List[np.ndarray]], y: np.ndarray
    ) -> "PhenologyGDDBaseline":
        """
        Learns parameters by minimizing MSE using a two-stage optimizer.
        """
        temp_data = self._get_temp_series(X)
        y_true = np.asarray(y, dtype=np.float32)

        # # 1. Subsample for speed (keeps fit() time consistent)
        # if len(temp_data) > 2000:
        #     idx = np.random.choice(len(temp_data), 2000, replace=False)
        #     temp_data_sub = [temp_data[i] for i in idx]
        #     y_sub = y_true[idx]
        # else:
        temp_data_sub, y_sub = temp_data, y_true

        def objective_function(params, grad):
            b_t, thr, t_up = params
            preds = np.array(
                [self._calc_prediction(t, b_t, thr, t_up) for t in temp_data_sub]
            )
            mse = np.mean((preds - y_sub) ** 2)
            return float(mse)

        # 2. Define Global Search Bounds [T_base, Threshold, T_upper]
        lb = [0.0, 50.0, 20.0]
        ub = [20.0, 5000.0, 45.0]

        # PHASE 1: Global Search (GN_DIRECT)
        # Finds the general valley in a non-smooth landscape
        logger.info("Phase 1: Global optimization (GN_DIRECT)...")
        opt_global = nlopt.opt(nlopt.GN_DIRECT, 3)
        opt_global.set_lower_bounds(lb)
        opt_global.set_upper_bounds(ub)
        opt_global.set_min_objective(objective_function)
        opt_global.set_maxeval(600)

        # Initial guess for global is the midpoint of bounds
        xopt = opt_global.optimize([10.0, 1200.0, 30.0])

        # PHASE 2: Local Refinement (LN_COBYLA)
        # Polishes the result within a 10% margin of the global winner
        logger.info("Phase 2: Local refinement (LN_COBYLA)...")
        margin = 0.1
        diff = np.array(ub) - np.array(lb)
        lb_local = np.maximum(lb, xopt - margin * diff)
        ub_local = np.minimum(ub, xopt + margin * diff)

        opt_local = nlopt.opt(nlopt.LN_COBYLA, 3)
        opt_local.set_lower_bounds(lb_local)
        opt_local.set_upper_bounds(ub_local)
        opt_local.set_min_objective(objective_function)
        opt_local.set_xtol_rel(1e-5)
        opt_local.set_maxeval(400)

        final_params = opt_local.optimize(xopt)
        self.base_temp, self.threshold, self.t_upper = final_params

        logger.success(
            "GDD Calibration: T_base={:.2f}, Threshold={:.2f}, T_upper={:.2f} | Train RMSE: {:.2f}",
            self.base_temp,
            self.threshold,
            self.t_upper,
            np.sqrt(opt_local.last_optimum_value()),
        )
        return self

    def predict(self, X: Union[np.ndarray, List[np.ndarray]]) -> np.ndarray:
        """
        Predicts the phenological stage index for a set of temperature sequences.
        """
        if self.base_temp is None:
            raise ValueError("Model must be fit() before prediction.")

        temp_data = self._get_temp_series(X)
        preds = [
            self._calc_prediction(t, self.base_temp, self.threshold, self.t_upper)
            for t in temp_data
        ]
        return np.asarray(preds, dtype=np.int64)
