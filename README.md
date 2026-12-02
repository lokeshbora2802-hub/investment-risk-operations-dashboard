# Investment Risk & Operations Dashboard

A risk and operations "control tower" for a **simulated $21m multi-asset fund** (12 shares, 6 bonds, 2 call options).
It answers two questions in one view: **how much could we lose?** (risk) and **what is broken in our processes?** (operations), then links the two.

> **All data is synthetic**, generated with a fixed random seed. The numbers show the *method*, not real markets.

![Dashboard charts](docs/dashboard_charts.png)

## Headline results (from the sample run)

| Area | Result |
|---|---|
| 1-day VaR 99% | about $0.66m (2.7% of exposure) by historical method; parametric and Monte Carlo within 6% |
| Expected shortfall 99% | about $0.81m |
| VaR backtest (250 days) | 4 exceptions: Basel **green** zone |
| Worst stress (2008-style) | about -41% of NAV |
| Bond expected loss | about $43k, mostly the B-rated bond |
| Settlement fail rate | 3.8% (threshold 3%) |
| High-priority reconciliation breaks | 15 (threshold 5) |
| Limit breaches | 2 (single-name 13% vs 10%; VaR 2.7% vs 2%) |

## What it covers

| Layer | Content |
|---|---|
| Data | Factor-model prices with fat tails and a crash episode; positions, trades, counterparties, reconciliation breaks |
| Market risk | VaR (historical, parametric, Monte Carlo) at 95/99%, expected shortfall, Basel traffic-light backtest, four stress scenarios, Black-Scholes price and Greeks |
| Credit risk | Bond expected loss = PD x LGD x market value; broker exposure vs limit |
| Quant | Sharpe, Sortino, max drawdown, beta, correlation in normal vs crash periods |
| Operations | Settlement fail rate by broker, break ageing and priority, limit checks |
| Link | Operational risk score = failed trade value x broker default probability x ageing, plus alert rules (including a combined risk + operations escalation) |

## Files

| File | Purpose |
|---|---|
| `control_tower.py` | Generates the data, runs all calculations, writes `dashboard.html` and `control_tower.db` |
| `dashboard.html` | Self-contained dashboard (download and open in a browser) |
| `Control_Tower_Model.xlsx` | The same model as **live Excel formulas** (20 sheets); the `Check` sheet compares it with the Python results |
| `build_excel.py` | Builds the Excel workbook from the Python model |
| `control_tower.db` | SQLite database of the generated tables |
| `docs/dashboard_charts.png` | Chart preview used above |

## Run it

```bash
pip install -r requirements.txt
python control_tower.py     # writes dashboard.html and control_tower.db
python build_excel.py       # writes Control_Tower_Model.xlsx
```

## Method notes and assumptions
- **VaR window:** the backtest uses a rolling 250-day historical VaR at 99% and compares it with the next day's loss (no look-ahead).
- **Options:** enter VaR at delta-equivalent exposure; stress tests fully revalue them with Black-Scholes.
- **Stress shocks:** share P&L = shock x beta; bond P&L = -duration x (rate + spread shock x rating multiplier) x value.
- **Parametric VaR** assumes normal returns, so it understates tail risk compared with the historical method here.
- **Monte Carlo** uses 50,000 draws from a multivariate normal with the return covariance (static values in the Excel version).
- **Limitations:** no transaction costs, FX or cash; correlations use the full sample for "normal"; probabilities of default are rating-table assumptions, not market-implied.

## Possible extensions
Real prices (e.g. via `yfinance`), a cash and FX layer, a Merton-style default model, Streamlit or Power BI front end, a SQL layer.
