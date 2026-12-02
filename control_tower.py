"""
Integrated Risk & Operations Control Tower  (sample project)
=============================================================
Run:  python control_tower.py
Output: control_tower.db (SQLite) and dashboard.html (open in any browser)

Layers
  1. Data      - synthetic prices (factor model + a crash episode), positions, trades, breaks
  2. Market    - VaR (historical / parametric / Monte Carlo), ES, backtest, stress tests, option Greeks
  3. Credit    - bond expected loss, counterparty exposure
  4. Quant     - Sharpe, Sortino, drawdown, beta, correlation
  5. Ops       - settlement fails, reconciliation breaks, limit breaches
  6. Link      - operational risk score (fails x counterparty PD), alert rules
  7. Dashboard - single HTML file
"""
import base64
import io
import sqlite3

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import norm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(7)
N = 750                                        # ~3 years of business days
DATES = pd.bdate_range(end="2026-12-02", periods=N)
ASOF = DATES[-1]

BLUE, RED, AMBER, GREEN, GREY = "#2563eb", "#dc2626", "#d97706", "#16a34a", "#94a3b8"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "figure.dpi": 110})

# =====================================================================  1. DATA
# ---- market factors (fat tails + a crash episode so risk numbers are interesting)
mkt = rng.normal(0.0011, 0.008, N)
mkt[300:325] = rng.normal(-0.005, 0.020, 25)                   # crash episode
SECTORS = ["Tech", "Financials", "Energy", "Health", "Consumer"]
sector_f = {s: rng.normal(0, 0.006, N) for s in SECTORS}

eq_def = [("TechCo A", "Tech", 1.3), ("TechCo B", "Tech", 1.5), ("Bank A", "Financials", 1.1),
          ("Bank B", "Financials", 1.2), ("Oil A", "Energy", 0.9), ("Oil B", "Energy", 1.0),
          ("Pharma A", "Health", 0.7), ("Pharma B", "Health", 0.8), ("Retail A", "Consumer", 1.0),
          ("Retail B", "Consumer", 0.9), ("Food A", "Consumer", 0.6), ("Chips A", "Tech", 1.6)]
bond_def = [("Bond Govt", "AAA", 7.0, 0.035), ("Bond Corp1", "AA", 5.0, 0.045),
            ("Bond Corp2", "A", 6.0, 0.052), ("Bond Corp3", "BBB", 5.5, 0.060),
            ("Bond HY1", "BB", 4.0, 0.080), ("Bond HY2", "B", 3.5, 0.100)]
RATINGS = ["AAA", "AA", "A", "BBB", "BB", "B"]
PD = {"AAA": 0.0002, "AA": 0.0005, "A": 0.001, "BBB": 0.004, "BB": 0.015, "B": 0.05}
LGD = 0.45

ret, price0 = {}, {}
for name, sec, beta in eq_def:
    idio = rng.standard_t(4, N) * 0.010 / np.sqrt(2)
    ret[name] = beta * mkt + sector_f[sec] + idio
    price0[name] = rng.uniform(40, 300)
dy = rng.normal(0, 0.0005, N)
for name, rt, dur, y in bond_def:
    spread = (-0.15 * mkt + rng.normal(0, 0.0003, N)) * (1 + 0.5 * RATINGS.index(rt))
    ret[name] = -dur * (dy + spread) + y / 252
    price0[name] = 100.0
rets = pd.DataFrame(ret, index=DATES)
prices = (1 + rets).cumprod() * pd.Series(price0)
last = prices.iloc[-1]

# ---- options: long calls on two equities, valued with Black-Scholes
R_FREE = 0.04


def bs_call(S, K, T, r, sig):
    d1 = (np.log(S / K) + (r + 0.5 * sig ** 2) * T) / (sig * np.sqrt(T))
    d2 = d1 - sig * np.sqrt(T)
    price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    delta = norm.cdf(d1)
    gamma = norm.pdf(d1) / (S * sig * np.sqrt(T))
    vega = S * norm.pdf(d1) * np.sqrt(T) / 100            # per 1 vol point
    return price, delta, gamma, vega


opt_def = [("Call TechCo A", "TechCo A", 1.00, 0.5, 0.30, 200), ("Call Bank A", "Bank A", 1.05, 0.5, 0.25, 150)]
rows = []
for name, und, k_pct, T, sig, contracts in opt_def:
    S = last[und]
    K = round(S * k_pct, 2)
    p, d, g, v = bs_call(S, K, T, R_FREE, sig)
    rows.append(dict(asset=name, type="Option", sector=dict((e[0], e[1]) for e in eq_def)[und], rating="",
                     qty=contracts * 100, price=p, mv=p * contracts * 100, exposure=d * S * contracts * 100,
                     underlying=und, K=K, T=T, sigma=sig, delta=d, gamma=g, vega=v, contracts=contracts))
opt_df = pd.DataFrame(rows)

# ---- positions (equity & bond quantities random, then force one concentrated name for the limit demo)
pos = []
for name, sec, beta in eq_def:
    q = int(rng.integers(2000, 9000))
    pos.append(dict(asset=name, type="Equity", sector=sec, rating="", qty=q, price=last[name],
                    mv=q * last[name], exposure=q * last[name], beta=beta))
for name, rt, dur, y in bond_def:
    q = int(rng.integers(3000, 9000))
    pos.append(dict(asset=name, type="Bond", sector="Fixed Income", rating=rt, qty=q, price=last[name],
                    mv=q * last[name], exposure=q * last[name], duration=dur))
positions = pd.concat([pd.DataFrame(pos), opt_df], ignore_index=True)
positions["qty"] = positions["qty"].astype(float)
# make TechCo B ~13% of exposure so a single-name limit breach appears
tot_wo = positions.exposure.sum() - positions.loc[positions.asset == "TechCo B", "exposure"].iloc[0]
target = 0.13 * tot_wo / (1 - 0.13)
i = positions.index[positions.asset == "TechCo B"][0]
positions.loc[i, ["qty", "mv", "exposure"]] = [target / last["TechCo B"], target, target]
positions["weight"] = positions.exposure / positions.exposure.sum()
EXPOSURE = positions.exposure.sum()
NAV = positions.mv.sum()

# ---- counterparties, trades, recon breaks
cps = pd.DataFrame({"counterparty": ["Broker A", "Broker B", "Broker C", "Broker D", "Broker E"],
                    "rating": ["AA", "A", "BBB", "BBB", "BB"], "limit": [40e6, 30e6, 20e6, 15e6, 8e6]})
cps["pd"] = cps.rating.map(PD)
n_tr = 400
tr = pd.DataFrame({
    "trade_id": [f"T{1000 + i}" for i in range(n_tr)],
    "counterparty": rng.choice(cps.counterparty, n_tr, p=[0.3, 0.25, 0.2, 0.15, 0.1]),
    "asset": rng.choice(positions.asset, n_tr),
    "side": rng.choice(["BUY", "SELL"], n_tr),
    "mv": rng.lognormal(12.2, 0.8, n_tr).round(0),
    "trade_date": rng.choice(DATES[-25:-2], n_tr),
})
fail_p = tr.counterparty.map({"Broker A": 0.01, "Broker B": 0.02, "Broker C": 0.04, "Broker D": 0.06, "Broker E": 0.12})
u = rng.random(n_tr)
tr["status"] = np.where(u < fail_p, "FAILED", np.where(u < fail_p + 0.05, "PENDING", "SETTLED"))
tr["fail_reason"] = np.where(tr.status == "FAILED",
                             rng.choice(["No stock/cash", "SSI mismatch", "Late affirmation", "Counterparty issue"], n_tr), "")
tr["age_days"] = (ASOF - pd.to_datetime(tr.trade_date)).dt.days

n_br = 28
br = pd.DataFrame({
    "break_id": [f"B{i:03d}" for i in range(n_br)],
    "type": rng.choice(["Timing", "Corporate action", "Pricing", "Missing at custodian", "Missing internal"], n_br),
    "mv": rng.lognormal(12.5, 1.0, n_br).round(0),
    "age_days": rng.integers(0, 15, n_br),
    "counterparty": rng.choice(cps.counterparty, n_br),
})
br["priority"] = np.where((br.mv > 600_000) | (br.age_days > 10), "High", np.where(br.mv > 200_000, "Medium", "Low"))

# =====================================================================  2. MARKET RISK
w = (positions.groupby("asset").exposure.sum() / EXPOSURE)
# option exposure maps onto its underlying's return series
w_ret = pd.Series(0.0, index=rets.columns)
for a, x in positions.set_index("asset").exposure.items():
    key = a if a in rets.columns else opt_df.set_index("asset").loc[a, "underlying"]
    w_ret[key] += x / EXPOSURE
port = rets @ w_ret                               # daily portfolio return series


def var_hist(r, q): return -np.percentile(r, 100 * (1 - q))
def var_param(r, q): return norm.ppf(q) * r.std() - r.mean()
def es_hist(r, q):
    v = -var_hist(r, q)
    return -r[r <= v].mean()


cov, mu = rets.cov().values, rets.mean().values
sims = rng.multivariate_normal(mu, cov, 50_000) @ w_ret.values
var_rows = []
for q in (0.95, 0.99):
    var_rows.append(dict(confidence=q, hist=var_hist(port, q), param=var_param(port, q),
                         monte_carlo=var_hist(pd.Series(sims), q), es_hist=es_hist(port, q)))
var_df = pd.DataFrame(var_rows)
for c in ("hist", "param", "monte_carlo", "es_hist"):
    var_df[c + "_usd"] = var_df[c] * EXPOSURE
VAR99 = var_df.loc[var_df.confidence == 0.99, "hist_usd"].iloc[0]
VAR99_PCT = var_df.loc[var_df.confidence == 0.99, "hist"].iloc[0]

# ---- backtest: rolling 250d historical VaR(99%) vs next-day loss, last 250 days
WIN = 250
roll_var = pd.Series(index=DATES, dtype=float)
for t in range(WIN, N):
    roll_var.iloc[t] = var_hist(port.iloc[t - WIN:t], 0.99)
bt = pd.DataFrame({"ret": port, "var": roll_var}).dropna().iloc[-250:]
bt["exceed"] = -bt.ret > bt["var"]
n_ex = int(bt.exceed.sum())
zone = "GREEN" if n_ex <= 4 else ("AMBER" if n_ex <= 9 else "RED")        # Basel traffic light, 250 days

# ---- stress tests (full revaluation for options, duration for bonds, beta for equities)
scenarios = {"2008-style crash": dict(eq=-0.40, dr=-0.010, ds=0.030, dvol=0.25),
             "COVID Mar-2020": dict(eq=-0.30, dr=-0.005, ds=0.020, dvol=0.30),
             "Rates +200bp": dict(eq=-0.08, dr=0.020, ds=0.003, dvol=0.05),
             "Equities -10%": dict(eq=-0.10, dr=0.0, ds=0.0, dvol=0.05)}
stress = []
for sname, s in scenarios.items():
    pnl = 0.0
    for _, p in positions.iterrows():
        if p.type == "Equity":
            pnl += p.mv * s["eq"] * p.beta
        elif p.type == "Bond":
            mult = 1 + 0.5 * RATINGS.index(p.rating)
            pnl += -p.duration * (s["dr"] + s["ds"] * mult) * p.mv
        else:
            und = positions.loc[positions.asset == p.underlying]
            b = und.beta.iloc[0]
            S0 = last[p.underlying]
            S1 = S0 * (1 + s["eq"] * b)
            new = bs_call(max(S1, 0.01), p.K, p["T"], R_FREE, p.sigma + s["dvol"])[0]
            pnl += (new - p.price) * p.contracts * 100
    stress.append(dict(scenario=sname, pnl=pnl, pct_nav=pnl / NAV))
stress_df = pd.DataFrame(stress)

# =====================================================================  3. CREDIT
bonds = positions[positions.type == "Bond"].copy()
bonds["pd"] = bonds.rating.map(PD)
bonds["expected_loss"] = bonds.pd * LGD * bonds.mv
EL_TOTAL = bonds.expected_loss.sum()

pend = tr[tr.status != "SETTLED"].groupby("counterparty").mv.sum().rename("open_exposure")
cps = cps.merge(pend, on="counterparty", how="left").fillna({"open_exposure": 0})
cps["utilisation"] = cps.open_exposure / cps.limit
cps["cp_expected_loss"] = cps.open_exposure * cps.pd * LGD

# =====================================================================  4. QUANT
ann = np.sqrt(252)
sharpe = (port.mean() * 252 - R_FREE) / (port.std() * ann)
downside = port[port < 0].std() * ann
sortino = (port.mean() * 252 - R_FREE) / downside
cum = (1 + port).cumprod()
max_dd = (cum / cum.cummax() - 1).min()
beta_p = np.cov(port, mkt)[0, 1] / mkt.var()
corr_normal = rets.corr().values[np.triu_indices(len(rets.columns), 1)].mean()
crash_rets = rets.iloc[300:325]
corr_crash = crash_rets.corr().values[np.triu_indices(len(rets.columns), 1)].mean()

# =====================================================================  5. OPERATIONS
fail_rate = (tr.status == "FAILED").mean()
fails_by_cp = tr.groupby("counterparty").apply(lambda d: (d.status == "FAILED").mean(), include_groups=False).rename("fail_rate")
breaches = []
for _, p in positions.iterrows():
    if p.weight > 0.10:
        breaches.append(dict(limit="Single-name > 10%", item=p.asset, value=p.weight, threshold=0.10))
sec_w = positions.groupby("sector").weight.sum()
for s, v in sec_w.items():
    if s != "Fixed Income" and v > 0.30:
        breaches.append(dict(limit="Sector > 30%", item=s, value=v, threshold=0.30))
for _, c in cps.iterrows():
    if c.utilisation > 0.80:
        breaches.append(dict(limit="Counterparty > 80% of limit", item=c.counterparty, value=c.utilisation, threshold=0.80))
if VAR99_PCT > 0.02:
    breaches.append(dict(limit="Mandate: 1d VaR99 > 2% NAV", item="Portfolio", value=VAR99_PCT, threshold=0.02))
breach_df = pd.DataFrame(breaches)

# =====================================================================  6. RISK x OPS LINK
failed = tr[tr.status == "FAILED"].merge(cps[["counterparty", "pd", "rating"]], on="counterparty")
failed["op_risk_score"] = failed.mv * failed.pd * (1 + failed.age_days / 5)
op_by_cp = failed.groupby("counterparty").op_risk_score.sum().reindex(cps.counterparty).fillna(0)
high_breaks = int((br.priority == "High").sum())
alerts = [
    ("VaR backtest", f"{n_ex} exceptions in 250d ({zone})", zone),
    ("Settlement fail rate", f"{fail_rate:.1%} (threshold 3%)", "RED" if fail_rate > 0.05 else ("AMBER" if fail_rate > 0.03 else "GREEN")),
    ("Open High-priority breaks", f"{high_breaks} (threshold 5)", "RED" if high_breaks > 5 else ("AMBER" if high_breaks > 2 else "GREEN")),
    ("Limit breaches", f"{len(breach_df)} active", "RED" if len(breach_df) > 2 else ("AMBER" if len(breach_df) else "GREEN")),
    ("Combined escalation", "VaR high AND many High breaks", "RED" if (VAR99_PCT > 0.02 and high_breaks > 5) else "GREEN"),
]

# =====================================================================  SQLITE
con = sqlite3.connect("control_tower.db")
prices.reset_index(names="date").melt("date", var_name="asset", value_name="price").to_sql("prices", con, if_exists="replace", index=False)
positions.drop(columns=["underlying"], errors="ignore").to_sql("positions", con, if_exists="replace", index=False)
tr.to_sql("trades", con, if_exists="replace", index=False)
br.to_sql("recon_breaks", con, if_exists="replace", index=False)
cps.to_sql("counterparties", con, if_exists="replace", index=False)
var_df.to_sql("var_results", con, if_exists="replace", index=False)
stress_df.to_sql("stress_results", con, if_exists="replace", index=False)
breach_df.to_sql("limit_breaches", con, if_exists="replace", index=False)
con.close()


# =====================================================================  DASHBOARD
def b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


charts = {}
# 1 return distribution
fig, ax = plt.subplots(figsize=(5.4, 3))
ax.hist(port * 100, bins=60, color=BLUE, alpha=.8)
v99, e99 = var_df.loc[1, "hist"] * 100, var_df.loc[1, "es_hist"] * 100
ax.axvline(-v99, color=RED, lw=2); ax.axvline(-e99, color=AMBER, lw=2, ls="--")
ax.text(-v99, ax.get_ylim()[1] * .92, f" VaR99 {v99:.2f}%", color=RED, ha="right")
ax.text(-e99, ax.get_ylim()[1] * .78, f" ES99 {e99:.2f}%", color=AMBER, ha="right")
ax.set_title("Daily portfolio returns (%)"); charts["dist"] = b64(fig)
# 2 backtest
fig, ax = plt.subplots(figsize=(5.4, 3))
ax.plot(bt.index, -bt["var"] * 100, color=GREY, label="-VaR99 (rolling 250d)")
ax.plot(bt.index, bt.ret * 100, color=BLUE, lw=.8, label="Daily return")
ex = bt[bt.exceed]
ax.scatter(ex.index, ex.ret * 100, color=RED, zorder=3, label=f"Exceptions ({n_ex})")
ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.1)); ax.set_title(f"VaR backtest, last 250 days: {zone}"); charts["bt"] = b64(fig)
# 3 var methods
fig, ax = plt.subplots(figsize=(5.4, 3))
x = np.arange(2); wd = 0.25
for k, (m, c) in enumerate([("hist", BLUE), ("param", GREY), ("monte_carlo", AMBER)]):
    vals = var_df[m + "_usd"] / 1e3
    ax.bar(x + (k - 1) * wd, vals, wd, color=c, label=m.replace("_", " "))
    for xi, vv in zip(x + (k - 1) * wd, vals):
        ax.text(xi, vv, f"{vv:,.0f}", ha="center", va="bottom", fontsize=7)
ax.set_xticks(x, ["95%", "99%"]); ax.set_ylabel("USD thousands"); ax.legend(frameon=False, fontsize=8)
ax.set_title("1-day VaR by method"); charts["var"] = b64(fig)
# 4 stress
fig, ax = plt.subplots(figsize=(5.4, 3))
ax.barh(stress_df.scenario, stress_df.pnl / 1e6, color=RED)
for yi, (pnl, pct) in enumerate(zip(stress_df.pnl / 1e6, stress_df.pct_nav)):
    ax.text(pnl * 0.02, yi, f"{pnl:,.1f}m ({pct:.0%})", va="center", ha="right", fontsize=8, color="white" if abs(pct) > .2 else "black")
ax.invert_yaxis(); ax.set_xlabel("P&L, USD millions"); ax.set_title("Stress test P&L"); charts["stress"] = b64(fig)
# 5 credit
fig, ax = plt.subplots(figsize=(5.4, 3))
ax.bar(bonds.asset.str.replace("Bond ", ""), bonds.expected_loss / 1e3, color=[BLUE, BLUE, BLUE, AMBER, RED, RED])
for xi, (vv, rt) in enumerate(zip(bonds.expected_loss / 1e3, bonds.rating)):
    ax.text(xi, vv, f"{rt}", ha="center", va="bottom", fontsize=8)
ax.set_ylabel("USD thousands"); ax.set_title(f"Bond expected loss (PD x LGD x MV), total {EL_TOTAL/1e3:,.0f}k"); charts["credit"] = b64(fig)
# 6 settlement fails
fig, ax = plt.subplots(figsize=(5.4, 3))
fr = fails_by_cp.reindex(cps.counterparty) * 100
ax.bar(fr.index, fr.values, color=[GREEN if v < 3 else (AMBER if v < 6 else RED) for v in fr.values])
ax.axhline(3, color=GREY, ls="--"); ax.text(-0.45, 3.15, "3% threshold", ha="left", fontsize=8, color="#475569")
ax.set_ylabel("Fail rate %"); ax.set_title("Settlement fail rate by counterparty"); charts["fails"] = b64(fig)
# 7 link
fig, ax = plt.subplots(figsize=(5.4, 3))
ax.bar(op_by_cp.index, op_by_cp.values / 1e3, color=BLUE)
ax.set_ylabel("Score (USD thousands)"); ax.set_title("Operational risk score = fail MV x PD x ageing"); charts["link"] = b64(fig)
# 8 breaks ageing
fig, ax = plt.subplots(figsize=(5.4, 3))
br["bucket"] = pd.cut(br.age_days, [-1, 1, 5, 10, 99], labels=["0-1d", "2-5d", "6-10d", "10d+"])
piv = br.pivot_table(index="bucket", columns="priority", values="break_id", aggfunc="count", observed=False).fillna(0)
piv = piv.reindex(columns=[c for c in ["Low", "Medium", "High"] if c in piv.columns])
bottom = np.zeros(len(piv))
for c, col in zip(piv.columns, [GREY, AMBER, RED]):
    ax.bar(piv.index.astype(str), piv[c], bottom=bottom, color=col, label=c); bottom += piv[c].values
ax.legend(frameon=False, fontsize=8); ax.set_title("Reconciliation breaks by age and priority"); charts["breaks"] = b64(fig)


def tile(label, value, sub="", colour="#0f172a"):
    return f'<div class="tile"><div class="tl">{label}</div><div class="tv" style="color:{colour}">{value}</div><div class="ts">{sub}</div></div>'


col = {"GREEN": GREEN, "AMBER": AMBER, "RED": RED}
worst = stress_df.loc[stress_df.pnl.idxmin()]
tiles = "".join([
    tile("NAV", f"${NAV/1e6:,.1f}m", f"{len(positions)} positions"),
    tile("1-day VaR 99%", f"${VAR99/1e6:,.2f}m", f"{VAR99_PCT:.2%} of exposure"),
    tile("Worst stress", f"{worst.pct_nav:.0%}", worst.scenario, RED),
    tile("Bond expected loss", f"${EL_TOTAL/1e3:,.0f}k", "1-year, PD x LGD"),
    tile("Settlement fail rate", f"{fail_rate:.1%}", f"{int((tr.status=='FAILED').sum())} of {n_tr} trades", AMBER if fail_rate > .03 else GREEN),
    tile("Open breaks (High)", f"{len(br)} ({high_breaks})", "reconciliation", AMBER),
    tile("Limit breaches", f"{len(breach_df)}", "active", RED if len(breach_df) else GREEN),
    tile("Backtest zone", zone, f"{n_ex} exceptions / 250d", col[zone]),
])
alert_rows = "".join(f'<tr><td>{a}</td><td>{d}</td><td><span class="pill" style="background:{col[s]}">{s}</span></td></tr>' for a, d, s in alerts)
breach_rows = "".join(f'<tr><td>{r.limit}</td><td>{r["item"]}</td><td>{r.value:.1%}</td><td>{r.threshold:.0%}</td></tr>' for _, r in breach_df.iterrows()) or '<tr><td colspan=4>None</td></tr>'
greeks_rows = "".join(f'<tr><td>{r.asset}</td><td>{r.K:,.2f}</td><td>{r.delta:.3f}</td><td>{r.gamma:.4f}</td><td>{r.vega:,.3f}</td><td>${r.exposure/1e3:,.0f}k</td></tr>' for _, r in opt_df.iterrows())
quant = (f"Sharpe {sharpe:.2f} | Sortino {sortino:.2f} | Max drawdown {max_dd:.1%} | Portfolio beta {beta_p:.2f} | "
         f"Avg pairwise correlation: normal {corr_normal:.2f} vs crash {corr_crash:.2f}")

html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Risk & Operations Control Tower</title>
<style>
body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;background:#f8fafc;color:#0f172a;margin:0;padding:24px 32px}}
h1{{margin:0 0 4px;font-size:22px}} .sub{{color:#64748b;margin-bottom:18px;font-size:13px}}
h2{{font-size:15px;margin:26px 0 10px;color:#334155;border-bottom:1px solid #e2e8f0;padding-bottom:4px}}
.tiles{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}
.tile{{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:12px 14px}}
.tl{{font-size:11px;color:#64748b;text-transform:uppercase;letter-spacing:.04em}} .tv{{font-size:24px;font-weight:700;margin:2px 0}} .ts{{font-size:11px;color:#94a3b8}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:10px}} .card img{{width:100%}}
table{{width:100%;border-collapse:collapse;background:#fff;border:1px solid #e2e8f0;border-radius:8px;font-size:13px}}
td,th{{padding:7px 10px;border-bottom:1px solid #f1f5f9;text-align:left}} th{{background:#f1f5f9;font-size:11px;text-transform:uppercase;color:#64748b}}
.pill{{color:#fff;border-radius:10px;padding:2px 10px;font-size:11px;font-weight:600}}
.note{{font-size:12px;color:#64748b;margin-top:6px}}
</style></head><body>
<h1>Risk &amp; Operations Control Tower</h1>
<div class="sub">As of {ASOF:%d %b %Y} | synthetic data for a multi-asset fund | exposure ${EXPOSURE/1e6:,.1f}m (options at delta-equivalent)</div>
<div class="tiles">{tiles}</div>
<h2>Alerts: where risk and operations meet</h2>
<table><tr><th>Check</th><th>Reading</th><th>Status</th></tr>{alert_rows}</table>
<h2>Market risk</h2>
<div class="grid"><div class="card"><img src="data:image/png;base64,{charts['dist']}"></div><div class="card"><img src="data:image/png;base64,{charts['bt']}"></div>
<div class="card"><img src="data:image/png;base64,{charts['var']}"></div><div class="card"><img src="data:image/png;base64,{charts['stress']}"></div></div>
<div class="note">{quant}</div>
<h2>Option Greeks (Black-Scholes)</h2>
<table><tr><th>Option</th><th>Strike</th><th>Delta</th><th>Gamma</th><th>Vega (per vol pt)</th><th>Delta-equiv. exposure</th></tr>{greeks_rows}</table>
<h2>Credit risk</h2>
<div class="grid"><div class="card"><img src="data:image/png;base64,{charts['credit']}"></div><div class="card"><img src="data:image/png;base64,{charts['link']}"></div></div>
<h2>Operations</h2>
<div class="grid"><div class="card"><img src="data:image/png;base64,{charts['fails']}"></div><div class="card"><img src="data:image/png;base64,{charts['breaks']}"></div></div>
<h2>Limit breaches</h2>
<table><tr><th>Limit</th><th>Item</th><th>Current</th><th>Threshold</th></tr>{breach_rows}</table>
</body></html>"""
open("dashboard.html", "w").write(html)

# =====================================================================  CONSOLE SUMMARY
print(f"NAV ${NAV:,.0f} | exposure ${EXPOSURE:,.0f}")
print(var_df[["confidence", "hist_usd", "param_usd", "monte_carlo_usd", "es_hist_usd"]].round(2).to_string(index=False))
print(f"Backtest: {n_ex} exceptions -> {zone}")
print(stress_df.round(3).to_string(index=False))
print(f"Bond EL ${EL_TOTAL:,.0f} | fail rate {fail_rate:.1%} | breaks {len(br)} (High {high_breaks}) | breaches {len(breach_df)}")
print(quant)
