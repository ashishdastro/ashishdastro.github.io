"""Draws every figure on the site from the files in data/."""
import tempfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from fontTools.ttLib import TTFont
from matplotlib import font_manager
from scipy.stats import f as fdist

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "figures"
INK, SOFT, GREY, RULE, ACCENT, PAPER = "#22262b", "#5a626b", "#8b939c", "#dfe1e3", "#1f5a85", "#fcfcfa"
font = TTFont(ROOT / "assets/fonts/source-sans-3-latin-400-normal.woff2")      # the site's own font, drawn as outlines
font.flavor = None
FONT = Path(tempfile.mkdtemp()) / "font.ttf"
font.save(FONT)
font_manager.fontManager.addfont(FONT)
NAME = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams.update({"svg.fonttype": "path", "font.family": NAME, "font.size": 12, "text.color": INK,
    "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": RULE, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": PAPER, "axes.facecolor": PAPER, "svg.hashsalt": "site"})


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None}, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def pricing():
    s = pd.read_csv(DATA / "pricing_benchmark.csv").query("n_paths == 5000").set_index("method")
    n = s.loc["Naive MC"]
    x, y = s.mean_runtime_seconds / n.mean_runtime_seconds, n.variance / s.variance
    fig, ax = plt.subplots(figsize=(5.7, 3.9))
    g = np.array([0.6, 700])
    ax.plot(g, g, color=SOFT, lw=1.5, ls=(0, (6, 4)))
    ax.text(14, 7, "Below the line: worse than\nnaive at equal runtime", color=SOFT, va="center")
    text = {"Naive MC": ("Naive", 10, -14), "Antithetic MC": ("Antithetic", 0, 12), "Control variate": ("Control variate", 0, 13), "Stacked MC": ("Cross-fitted\npolynomial", 12, -10)}
    for m in s.index:
        ax.plot(x[m], y[m], "o", ms=10, color=ACCENT if m == "Stacked MC" else GREY, mec=PAPER, mew=2, zorder=3)
        t, dx, dy = text[m]
        ax.annotate(t, (x[m], y[m]), (dx, dy), textcoords="offset points", ha="center" if dx == 0 else "left")
    ax.set(xscale="log", yscale="log", xlim=g, ylim=(0.6, 400), xlabel="Runtime, multiple of naive (log scale)", ylabel="Variance reduction (log scale)")
    ax.set_xticks([1, 10, 100], ["1×", "10×", "100×"]); ax.set_yticks([1, 10, 100], ["1×", "10×", "100×"]); ax.minorticks_off()
    ax.grid(color=RULE, lw=0.8); ax.set_axisbelow(True)
    save(fig, "pricing-efficiency")


def hermite():
    h = pd.read_csv(DATA / "hermite_limits.csv")
    s = pd.read_csv(DATA / "pricing_benchmark.csv").query("n_paths == 5000").set_index("method")
    r = s.variance["Naive MC"] / s.variance["Stacked MC"]
    lo, hi = r / fdist.ppf(0.975, 99, 99), r / fdist.ppf(0.025, 99, 99)
    fig, ax = plt.subplots(figsize=(5.7, 3.7))
    ax.plot(h.degree, h.limit, "-o", color=GREY, lw=2, ms=8, mec=PAPER, mew=2)
    ax.errorbar([5.18], [r], yerr=[[r - lo], [hi - r]], fmt="o", ms=9, color=ACCENT, mec=PAPER, mew=1.5, elinewidth=2, zorder=4)
    ax.annotate("Measured, degree 5:\n139×, 95% interval 94× to 207×", (5.18, lo), (5.4, 48), va="center")
    ax.annotate("Theoretical limit", (9, h.limit[8]), (-8, 14), textcoords="offset points", ha="right")
    ax.set(xlabel="Polynomial degree of the surrogate", ylabel="Variance reduction", ylim=(0, 500), xlim=(0.6, 10.4))
    ax.set_xticks(range(1, 11)); ax.set_yticks(range(0, 501, 100), [f"{t}×" for t in range(0, 501, 100)])
    ax.yaxis.grid(True, color=RULE, lw=0.8); ax.set_axisbelow(True)
    save(fig, "hermite-limit")


def card():
    """Preview image for shared links."""
    fig = plt.figure(figsize=(12, 6.3), dpi=100)
    fig.text(0.08, 0.60, "Ashish Mishra, Ph.D.", fontsize=54)
    fig.text(0.08, 0.46, "Quantitative Research | Stochastic Modeling | Systematic Trading", fontsize=25, color=SOFT)
    fig.savefig(ROOT / "assets" / "card.png", metadata={"Software": None})
    plt.close(fig)


def forest(ax, rows, label):
    """rows: (name, centre, low, high, colour), top to bottom."""
    y = np.arange(len(rows))[::-1]
    ax.axvline(0, color=SOFT, lw=1.5, ls=(0, (6, 4)), zorder=1)
    for yi, (_, m, lo, hi, c) in zip(y, rows):
        ax.plot([lo, hi], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.plot(m, yi, "o", ms=9, color=c, mec=PAPER, mew=1.5, zorder=3)
    ax.set_yticks(y, [r[0] for r in rows]); ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["left"].set_visible(False); ax.set_ylim(-0.6, len(rows) - 0.4); ax.set_xlabel(label)
    ax.xaxis.grid(True, color=RULE, lw=0.8); ax.set_axisbelow(True)


def equity():
    d, h = (pd.read_csv(DATA / f"equity_{p}.csv", index_col=0) for p in ("development", "holdout"))
    rows = []
    for k, name in (("momentum", "Momentum"), ("low_volatility", "Low volatility"), ("reversal", "Reversal")):
        for t, p, c in ((d, "2017–2023", GREY), (h, "2024–2026", ACCENT)):
            q = t.loc[k]; rows.append((f"{name}, {p}", q["mean"], q.ci_low, q.ci_high, c))
    fig, ax = plt.subplots(figsize=(5.7, 3.5))
    forest(ax, rows, "Mean monthly rank correlation, 95% interval")
    save(fig, "equity-ic")


def regimes():
    p = DATA / "regime_intervals.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    d = d[d.model.isin(["hmm", "jump"])]
    rows = [(f"{r.asset}, {'HMM' if r.model == 'hmm' else 'jump model'}", r.gain, r.low, r.high, ACCENT if r.model == "jump" else GREY) for r in d.itertuples()]
    fig, ax = plt.subplots(figsize=(5.7, 3.5))
    forest(ax, rows, "Sharpe ratio minus buy-and-hold, 95% interval")
    save(fig, "regime-sharpe")


def penalty():
    order = [0, 0.3, 1, 3, 10, 30]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 3.4), sharey=True)
    for ax, a in zip(axes, ("SPY", "QQQ", "BTC")):
        d = pd.read_csv(DATA / f"regime_sensitivity_{a}.csv")
        base = d.sharpe[0]
        d = d[(d.cost_bps == 5) & (d.delay == 1)].set_index("model").loc[[f"jump {p:g}" for p in order]]
        x = np.arange(len(order))
        ax.axhline(0, color=SOFT, lw=1.5, ls=(0, (6, 4)), zorder=1)
        ax.vlines(x, d.gain_low, d.gain_high, color=[ACCENT if p == 1 else GREY for p in order], lw=2)
        ax.scatter(x, d.sharpe - base, s=70, c=[ACCENT if p == 1 else GREY for p in order], edgecolors=PAPER, linewidths=1.5, zorder=3)
        ax.set_xticks(x, [f"{p:g}" for p in order]); ax.set_title(a, fontsize=12, loc="left", color=INK)
        ax.yaxis.grid(True, color=RULE, lw=0.8); ax.set_axisbelow(True)
    axes[0].set_ylabel("Sharpe minus buy-and-hold"); axes[1].set_xlabel("Switching penalty")
    fig.tight_layout(w_pad=1)
    save(fig, "regime-penalty")


def costs():
    d = pd.read_csv(DATA / "equity_costs.csv", index_col=0)
    y, names = [], []
    fig, ax = plt.subplots(figsize=(5.9, 3.2))
    for i, (k, n) in enumerate((("momentum", "Momentum"), ("low_volatility", "Low volatility"), ("reversal", "Reversal"), ("combination", "Combination"))):
        r = d.loc[f"{k} | long_short | equal"] * 100
        ax.plot([r["0 bps"], r["base"]], [3 - i] * 2, color=RULE, lw=3, zorder=1)
        ax.plot(r["0 bps"], 3 - i, "o", ms=9, color=GREY, mec=PAPER, mew=1.5, label="No trading costs" if i == 0 else None)
        ax.plot(r["base"], 3 - i, "o", ms=9, color=ACCENT, mec=PAPER, mew=1.5, label="10 bps each way" if i == 0 else None)
        y.append(3 - i); names.append(n)
    ax.axvline(0, color=SOFT, lw=1.5, ls=(0, (6, 4)), zorder=0)
    ax.set_yticks(y, names); ax.tick_params(axis="y", length=0, labelcolor=INK); ax.spines["left"].set_visible(False)
    ax.set(xlabel="Mean annual return of the long-short portfolio, %", ylim=(-0.5, 3.5)); ax.xaxis.grid(True, color=RULE, lw=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handletextpad=0.2)
    save(fig, "equity-costs")


def history():
    d = pd.read_csv(DATA / "equity_french_spreads.csv", index_col=0).loc["1963-07":]
    x = [int(m[:4]) + (int(m[5:]) - 1) / 12 for m in d.index]
    c = d.cumsum() * 100
    fig, ax = plt.subplots(figsize=(6.3, 3.7))
    for k, n, col in (("momentum", "Momentum", ACCENT), ("reversal", "Reversal", INK), ("low_volatility", "Low volatility", GREY)):
        ax.plot(x, c[k], color=col, lw=1.8)
        ax.annotate(n, (x[-1], c[k].iloc[-1]), (6, 0), textcoords="offset points", va="center")
    ax.axhline(0, color=SOFT, lw=1); ax.set(ylabel="Running sum of monthly spreads, %", xlim=(1963, 2027))
    ax.yaxis.grid(True, color=RULE, lw=0.8); ax.set_axisbelow(True)
    save(fig, "equity-history")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    card(); pricing(); hermite(); equity(); regimes(); penalty(); costs(); history()
