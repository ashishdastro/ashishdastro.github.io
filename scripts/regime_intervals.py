"""Block-bootstrap intervals for the Sharpe gain of each regime model over buy-and-hold.

Needs market-regime-detection-ml (commit 0965af7) installed, and access to Yahoo Finance.
    python scripts/regime_intervals.py            # writes data/regime_intervals.csv; allow about 15 minutes
"""
from pathlib import Path
import numpy as np, pandas as pd
from market_regime.backtest import backtest_regime_strategy
from market_regime.data import download_prices
from market_regime.features import compute_regime_features
from market_regime.jump_model import JumpModel
from market_regime.metrics import performance_metrics
from market_regime.models import GaussianHMMRegimeModel, KMeansRegimeModel
from market_regime.validation import walk_forward_predict

END, WARMUP, WINDOW, BLOCK, DRAWS = "2026-08-24", 756, 2016, 20, 2000
ASSETS = {"SPY": ("SPY", "1993-01-29", 252), "QQQ": ("QQQ", "1999-03-10", 252), "BTC": ("BTC-USD", "2014-09-17", 365)}
MODELS = {"kmeans": KMeansRegimeModel, "hmm": GaussianHMMRegimeModel, "jump": lambda: JumpModel(jump_penalty=1.0, n_init=2, max_iter=50)}


def interval(strategy, benchmark, periods):
    pair, n, rng = np.c_[strategy, benchmark], len(benchmark), np.random.default_rng(0)
    gains = np.empty(DRAWS)
    for k in range(DRAWS):
        start = rng.integers(0, n, n // BLOCK + 1)
        sample = pair[((start[:, None] + np.arange(BLOCK)) % n).ravel()[:n]]
        sharpe = sample.mean(axis=0) / sample.std(axis=0) * periods ** 0.5
        gains[k] = sharpe[0] - sharpe[1]
    return np.quantile(gains, [0.025, 0.975])


if __name__ == "__main__":
    rows = []
    for asset, (symbol, start, periods) in ASSETS.items():
        returns = download_prices(symbol, start, END).pct_change().dropna()
        features = compute_regime_features(returns)
        returns = returns.reindex(features.index)
        test = returns.iloc[WARMUP:]
        base = performance_metrics(test)["sharpe"]
        for name, make in MODELS.items():
            signal = walk_forward_predict(features, returns, make, max_train_size=WINDOW)
            result = backtest_regime_strategy(test, signal)
            m = performance_metrics(result.strategy_return, result.position)
            low, high = interval(result.strategy_return, test, periods)
            rows.append((asset, name, round(m["sharpe"], 3), round(base, 3), round(m["sharpe"] - base, 3), round(low, 2), round(high, 2), round(m["switches_per_year"], 2)))
    out = pd.DataFrame(rows, columns=["asset", "model", "sharpe", "buy_and_hold", "gain", "low", "high", "switches_per_year"])
    out.to_csv(Path(__file__).resolve().parents[1] / "data" / "regime_intervals.csv", index=False)
    print(out.to_string(index=False))
