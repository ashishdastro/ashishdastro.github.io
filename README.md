# ashishdastro.github.io

Source of [ashishdastro.github.io](https://ashishdastro.github.io), built with [Quarto](https://quarto.org) 1.11.

Ashish Mishra: [LinkedIn](https://linkedin.com/in/ashishdastro) · [Google Scholar](https://scholar.google.com/citations?user=OjJ7OEIAAAAJ&hl=en) · [US Chess](https://ratings.uschess.org/player/16280074)

```bash
quarto preview                      # local preview
pip install -r scripts/requirements.txt
python scripts/hermite_limits.py    # theory for the pricing article
python scripts/figures.py           # redraws every figure from data/
```

| File in `data/` | Source |
|---|---|
| `pricing_benchmark.csv` | `run_benchmark.py --repeats 100` in quant-ml-derivatives-pricing, commit 9a3f0d7 |
| `equity_*.csv` | `results/factors` and `results/holdout_corrected` in equity-factor-research, commit acf2d45 |
| `regime_intervals.csv` | `scripts/regime_intervals.py`, using market-regime-detection-ml, commit 0965af7 |
| `equity_costs.csv`, `equity_french_spreads.csv` | `results/portfolios` and `results/long_history` in equity-factor-research, commit acf2d45 |
| `regime_sensitivity_*.csv` | `scripts/regime_sensitivity.py`, one file per asset |
| `hermite_*.csv` | `scripts/hermite_limits.py` |

Fonts (Source Serif 4, Source Sans 3) and KaTeX are included with their licences in `assets/`.

The rendered pages (`*.html`, `site_libs/`) are committed for now, so the site also publishes when GitHub Pages is set to
serve the `main` branch. Once the Pages source is "GitHub Actions", delete them; the workflow builds the site.
`quarto render` removes these copies, so copy them back from `_site/` before each commit until then.
