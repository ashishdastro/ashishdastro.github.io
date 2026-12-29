"""Sensitivity of the regime results to the switching penalty, trading costs, delay and the HMM block-start rule.

Needs market-regime-detection-ml (commit 0965af7) installed, and access to Yahoo Finance.
    python scripts/regime_sensitivity.py SPY      # or QQQ, BTC; writes data/regime_sensitivity_SPY.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from market_regime.backtest import backtest_regime_strategy
from market_regime.data import download_prices
from market_regime.features import compute_regime_features
from market_regime.jump_model import JumpModel
from market_regime.metrics import performance_metrics
from market_regime.models import GaussianHMMRegimeModel
from market_regime.validation import walk_forward_predict

from regime_intervals import ASSETS, END, WARMUP, WINDOW, interval


class CorrectedHMM(GaussianHMMRegimeModel):
    """Moves the last training state through the transition matrix before the first test day."""

    def predict_online(self, X, initial_state=None):
        p, states = np.eye(self.n_components)[initial_state], []
        for l in self._log_emissions(X):
            p = (p @ self.model.transmat_) * np.exp(l - l.max())
            p /= p.sum()
            states.append(p.argmax())
        return np.array(states)


class FastJumpModel(JumpModel):
    """Same dynamic program as JumpModel for two states, with plain floats instead of small arrays."""

    def _optimal_path(self, costs, initial_state=None):
        lam, n = self.jump_penalty, len(costs)
        c0, c1 = costs[:, 0].tolist(), costs[:, 1].tolist()
        a = c0[0] + (lam if initial_state == 1 else 0.0)
        b = c1[0] + (lam if initial_state == 0 else 0.0)
        from0, from1 = [0] * n, [0] * n
        for t in range(1, n):
            sa, sb = b + lam < a, a + lam <= b            # ties go to state 0, as argmin does
            from0[t], from1[t] = int(sa), 0 if sb else 1
            a, b = c0[t] + (b + lam if sa else a), c1[t] + (a + lam if sb else b)
        states = np.empty(n, dtype=np.int64)
        states[-1] = int(b < a)
        for t in range(n - 1, 0, -1):
            states[t - 1] = from1[t] if states[t] else from0[t]
        return states, float(min(a, b))


if __name__ == "__main__":
    asset = sys.argv[1]
    symbol, start, periods = ASSETS[asset]
    returns = download_prices(symbol, start, END).pct_change().dropna()
    features = compute_regime_features(returns)
    returns = returns.reindex(features.index)
    test = returns.iloc[WARMUP:]
    rng, probe = np.random.default_rng(1), JumpModel(jump_penalty=0.7)
    for _ in range(50):                                    # the fast path must agree with the original
        c = rng.random((60, 2))
        assert np.array_equal(probe._optimal_path(c, 1)[0], FastJumpModel(jump_penalty=0.7)._optimal_path(c, 1)[0])
    models = {f"jump {p:g}": (lambda p=p: FastJumpModel(jump_penalty=p, n_init=2, max_iter=50)) for p in (0, 0.3, 1, 3, 10, 30)}
    models |= {"hmm": GaussianHMMRegimeModel, "hmm corrected": CorrectedHMM}
    base, rows = performance_metrics(test), []
    rows.append((asset, "buy and hold", 0, 0, *(round(base[k], 3) for k in ("sharpe", "cagr", "volatility", "max_drawdown")), 0, 1, None, None))
    for name, make in models.items():
        signal = walk_forward_predict(features, returns, make, max_train_size=WINDOW)
        for cost, delay in ((5, 1), (0, 1), (20, 1), (5, 2)):
            r = backtest_regime_strategy(test, signal, transaction_cost_bps=cost, trading_delay=delay)
            m = performance_metrics(r.strategy_return, r.position)
            low, high = interval(r.strategy_return, test, periods)
            rows.append((asset, name, cost, delay, *(round(m[k], 3) for k in ("sharpe", "cagr", "volatility", "max_drawdown")),
                         round(m["switches_per_year"], 2), round(r.position.mean(), 3), round(low, 2), round(high, 2)))
    out = pd.DataFrame(rows, columns=["asset", "model", "cost_bps", "delay", "sharpe", "cagr", "volatility", "max_drawdown", "switches_per_year", "exposure", "gain_low", "gain_high"])
    out.to_csv(Path(__file__).resolve().parents[1] / "data" / f"regime_sensitivity_{asset}.csv", index=False)
    print(out.to_string(index=False))
