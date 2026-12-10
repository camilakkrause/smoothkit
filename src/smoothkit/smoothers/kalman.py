"""Continuous-time state-space Kalman filter and Rauch-Tung-Striebel (RTS) smoother."""

from __future__ import annotations

import math
from typing import Literal, Optional, Tuple, Union

import numpy as np
from scipy import optimize

from ..base import BaseSmoother, SmoothingResult
from ..diagnostics.noise import estimate_noise


def _integrated_wiener_mats(dt: float, order: int, q: float) -> Tuple[np.ndarray, np.ndarray]:
    """Transition `F(dt)` and process noise covariance `Q(dt)` for order-`d` IWP."""
    d = order
    F = np.eye(d, dtype=np.float64)
    for i in range(d):
        for j in range(i + 1, d):
            F[i, j] = (dt ** (j - i)) / float(math.factorial(j - i))

    Q = np.zeros((d, d), dtype=np.float64)
    for i in range(d):
        for j in range(d):
            power = 2 * d - 1 - i - j
            denom = (
                math.factorial(d - 1 - i)
                * math.factorial(d - 1 - j)
                * power
            )
            Q[i, j] = q * (dt ** power) / float(denom)
    return F, Q


def _kalman_rts_pass(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    valid: np.ndarray,
    order: int,
    q: float,
    r: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run forward Kalman filter and backward RTS smoother.

    Returns `(m_smooth, P_smooth, neg_loglik)`.
    """
    n = x.size
    d = order
    obs_mask = valid & (w > 0.0)
    if not np.any(obs_mask):
        raise ValueError("At least one finite data point with positive weight is required.")
    first_valid = int(np.flatnonzero(obs_mask)[0])
    y_scale = max(float(np.var(y[obs_mask])), 1.0)

    m_filt = np.zeros((n, d), dtype=np.float64)
    P_filt = np.zeros((n, d, d), dtype=np.float64)
    m_pred = np.zeros((n, d), dtype=np.float64)
    P_pred = np.zeros((n, d, d), dtype=np.float64)
    F_list = np.zeros((max(n - 1, 0), d, d), dtype=np.float64)

    # Diffuse initial prior centered at first observation
    m0 = np.zeros(d, dtype=np.float64)
    m0[0] = float(y[first_valid])
    P0 = np.diag([1e6 * y_scale] * d)

    neg_ll = 0.0
    I_d = np.eye(d, dtype=np.float64)

    for k in range(n):
        if k == 0:
            mp = m0
            Pp = P0
        else:
            dt = max(float(x[k] - x[k - 1]), 1e-12)
            Fk, Qk = _integrated_wiener_mats(dt, d, q)
            F_list[k - 1] = Fk
            mp = Fk @ m_filt[k - 1]
            Pp = Fk @ P_filt[k - 1] @ Fk.T + Qk
            Pp = 0.5 * (Pp + Pp.T)

        m_pred[k] = mp
        P_pred[k] = Pp

        if valid[k] and w[k] > 0.0:
            rk = r / float(w[k])
            S = float(Pp[0, 0]) + rk
            S = max(S, 1e-30)
            innov = float(y[k]) - float(mp[0])
            if k > first_valid:
                neg_ll += 0.5 * (np.log(2.0 * np.pi * S) + (innov * innov) / S)
            K = Pp[:, 0] / S  # shape (d,)
            m_upd = mp + K * innov
            # Joseph stabilized update: (I - K H) P (I - K H)^T + K R K^T
            IKH = I_d.copy()
            IKH[:, 0] -= K
            P_upd = IKH @ Pp @ IKH.T + rk * np.outer(K, K)
            P_upd = 0.5 * (P_upd + P_upd.T)
        else:
            m_upd = mp
            P_upd = Pp

        m_filt[k] = m_upd
        P_filt[k] = P_upd

    # Backward RTS smoother
    m_smooth = np.empty_like(m_filt)
    P_smooth = np.empty_like(P_filt)
    m_smooth[-1] = m_filt[-1]
    P_smooth[-1] = P_filt[-1]

    for k in range(n - 2, -1, -1):
        Fk = F_list[k]
        Pp_next = P_pred[k + 1]
        # Solve C_k = P_filt[k] Fk^T Pp_next^{-1} stably
        try:
            Ck = np.linalg.solve(Pp_next.T, Fk @ P_filt[k].T).T
        except np.linalg.LinAlgError:
            Ck = P_filt[k] @ Fk.T @ np.linalg.pinv(Pp_next, rcond=1e-12)
        m_smooth[k] = m_filt[k] + Ck @ (m_smooth[k + 1] - m_pred[k + 1])
        Pk = P_filt[k] + Ck @ (P_smooth[k + 1] - Pp_next) @ Ck.T
        P_smooth[k] = 0.5 * (Pk + Pk.T)

    return m_smooth, P_smooth, float(neg_ll)


class KalmanSmoother(BaseSmoother):
    """State-space continuous-time Kalman filter + RTS smoother.

    Uses an order-`d` integrated Wiener process (`1`=local level, `2`=local linear trend,
    `3`=integrated acceleration) over exact intervals `dt_k = x_{k+1} - x_k`, handling
    non-uniform spacing, NaN gaps, sample weights, and optional MLE noise tuning.

    Parameters
    ----------
    order : {1, 2, 3}, default=2
        State dimension / smoothness order.
    process_noise : float, optional
        Process noise spectral density `q`. Estimated by MLE if None and `optimize_noise=True`.
    measurement_noise : float, optional
        Observation variance `r`. Estimated from `estimate_noise(y)^2` or MLE if None.
    optimize_noise : bool, default=True
        If True, maximizes Gaussian innovations log-likelihood for missing noise parameters.
    """

    def __init__(
        self,
        order: Literal[1, 2, 3] = 2,
        process_noise: Optional[float] = None,
        measurement_noise: Optional[float] = None,
        optimize_noise: bool = True,
    ) -> None:
        self.order = order
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.optimize_noise = optimize_noise

    def _fit(self, x_or_y, y=None, *, weights=None) -> SmoothingResult:
        if self.order not in (1, 2, 3):
            raise ValueError(f"`order` must be 1, 2, or 3, got {self.order}.")
        if self.process_noise is not None and float(self.process_noise) <= 0.0:
            raise ValueError("`process_noise` must be strictly positive.")
        if self.measurement_noise is not None and float(self.measurement_noise) <= 0.0:
            raise ValueError("`measurement_noise` must be strictly positive.")

        val = self._validate_1d(x_or_y, y, weights=weights, sort_x=True)
        x = val.x
        y_s = val.y
        valid = val.valid_mask
        w = np.where(valid, val.weights, 0.0)

        sigma_est = estimate_noise(y_s, x=x)
        y_var = max(float(np.var(y_s[valid])), 1e-12)
        dx_med = max(float(np.median(np.diff(x))) if x.size > 1 else 1.0, 1e-12)

        r_init = (
            float(self.measurement_noise)
            if self.measurement_noise is not None
            else max(sigma_est * sigma_est, 1e-8 * y_var)
        )
        q_init = (
            float(self.process_noise)
            if self.process_noise is not None
            else max(y_var / (dx_med ** (2 * self.order - 1)) * 0.01, 1e-12)
        )

        q_opt = q_init
        r_opt = r_init

        if self.optimize_noise and (self.process_noise is None or self.measurement_noise is None):
            if self.process_noise is None and self.measurement_noise is None:
                theta0 = np.log([q_init, r_init])
                bounds = [(np.log(q_init) - 12.0, np.log(q_init) + 12.0), (np.log(r_init) - 10.0, np.log(r_init) + 8.0)]

                def _obj(th: np.ndarray) -> float:
                    _, _, nll = _kalman_rts_pass(
                        x, y_s, w, valid, self.order, float(np.exp(th[0])), float(np.exp(th[1]))
                    )
                    return nll

                res = optimize.minimize(_obj, theta0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 40})
                q_opt, r_opt = float(np.exp(res.x[0])), float(np.exp(res.x[1]))
            elif self.process_noise is None:
                res = optimize.minimize_scalar(
                    lambda lq: _kalman_rts_pass(x, y_s, w, valid, self.order, float(np.exp(lq)), r_opt)[2],
                    bounds=(np.log(q_init) - 14.0, np.log(q_init) + 14.0),
                    method="bounded",
                    options={"maxiter": 30},
                )
                q_opt = float(np.exp(res.x))
            else:
                res = optimize.minimize_scalar(
                    lambda lr: _kalman_rts_pass(x, y_s, w, valid, self.order, q_opt, float(np.exp(lr)))[2],
                    bounds=(np.log(r_init) - 10.0, np.log(r_init) + 10.0),
                    method="bounded",
                    options={"maxiter": 30},
                )
                r_opt = float(np.exp(res.x))

        m_smooth, P_smooth, neg_ll = _kalman_rts_pass(x, y_s, w, valid, self.order, q_opt, r_opt)
        y_smooth_s = m_smooth[:, 0]
        std_err_s = np.sqrt(np.maximum(P_smooth[:, 0, 0], 0.0))

        self._x_sorted_ = x
        self._y_sorted_ = y_s
        self._w_sorted_ = w
        self._valid_sorted_ = valid
        self._q_opt_ = q_opt
        self._r_opt_ = r_opt
        self._states_sorted_ = m_smooth
        self._P_sorted_ = P_smooth

        if val.inv_order is not None:
            x_out = x[val.inv_order]
            y_orig = y_s[val.inv_order]
            y_smooth = y_smooth_s[val.inv_order]
            std_err = std_err_s[val.inv_order]
            states_out = m_smooth[val.inv_order]
        else:
            x_out = x
            y_orig = y_s
            y_smooth = y_smooth_s
            std_err = std_err_s
            states_out = m_smooth

        self._raw_y_ = y_orig
        return SmoothingResult(
            y_smooth=y_smooth,
            x=x_out,
            residuals=y_orig - y_smooth,
            std_err=std_err,
            sigma=float(np.sqrt(r_opt)),
            params={
                "order": self.order,
                "process_noise": q_opt,
                "measurement_noise": r_opt,
            },
            metadata={
                "states": states_out,
                "log_likelihood": -neg_ll,
            },
        )

    def _joint_rts_eval(self, x_new: np.ndarray, state_idx: int) -> np.ndarray:
        xq = np.asarray(x_new, dtype=np.float64).ravel()
        n = self._x_sorted_.size
        m = xq.size
        x_comb = np.concatenate([self._x_sorted_, xq])
        y_comb = np.concatenate([self._y_sorted_, np.full(m, np.nan)])
        w_comb = np.concatenate([self._w_sorted_, np.zeros(m)])
        v_comb = np.concatenate([self._valid_sorted_, np.zeros(m, dtype=bool)])

        order_idx = np.argsort(x_comb, kind="mergesort")
        inv_idx = np.empty_like(order_idx)
        inv_idx[order_idx] = np.arange(order_idx.size)

        m_sm, _, _ = _kalman_rts_pass(
            x_comb[order_idx],
            y_comb[order_idx],
            w_comb[order_idx],
            v_comb[order_idx],
            self.order,
            self._q_opt_,
            self._r_opt_,
        )
        m_back = m_sm[inv_idx]
        return m_back[n:, state_idx].reshape(x_new.shape)

    def _predict(self, x_new: np.ndarray) -> np.ndarray:
        return self._joint_rts_eval(x_new, state_idx=0)

    def _derivative(self, x_new: np.ndarray, order: int = 1) -> np.ndarray:
        if order < self.order:
            return self._joint_rts_eval(x_new, state_idx=order)
        return super()._derivative(x_new, order=order)


def kalman_smooth(
    x_or_y,
    y=None,
    *,
    order: Literal[1, 2, 3] = 2,
    process_noise: Optional[float] = None,
    measurement_noise: Optional[float] = None,
    optimize_noise: bool = True,
    weights=None,
    return_result: bool = False,
) -> Union[np.ndarray, SmoothingResult]:
    """Apply continuous-time Kalman / RTS smoothing."""
    est = KalmanSmoother(
        order=order,
        process_noise=process_noise,
        measurement_noise=measurement_noise,
        optimize_noise=optimize_noise,
    ).fit(x_or_y, y, weights=weights)
    return est.result_ if return_result else est.y_smooth_
