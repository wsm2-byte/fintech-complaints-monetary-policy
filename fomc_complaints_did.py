#!/usr/bin/env python3
"""
Fintech vs. bank consumer complaints around FOMC rate decisions (final version).

Replication code for:
"Funding Structure and Service Quality: Do Fintech Lenders' Consumer Complaint
Outcomes Respond Differently to Monetary Policy Shocks Than Traditional Banks?"

USAGE
    # real data: download complaints.csv.zip from
    # https://www.consumerfinance.gov/data-research/consumer-complaints/
    python fomc_complaints_did.py --cfpb complaints.csv.zip --outdir results

    # pipeline self-test on SIMULATED data (never report these numbers as results)
    python fomc_complaints_did.py --synthetic --outdir synthetic_test --reps 199

OPTIONS
    --dgs2 PATH_OR_URL   FRED two-year Treasury yield (series DGS2) as CSV. If omitted,
                         the script tries the FRED download URL and skips the market-rate
                         robustness check if the download fails.
    --reps N             wild-cluster-bootstrap replications (default 999)
    --no-save-filtered   do not write complaints_filtered.csv.gz

Only numpy, pandas, scipy and matplotlib are required (no statsmodels).
All regressions are fixed-effects OLS with standard errors clustered by firm; wild
cluster bootstrap-t p values (null imposed, Rademacher weights; Cameron, Gelbach, &
Miller, 2008) are reported alongside because the number of clusters is small.

NOTE ON OUTCOMES
    The CFPB discontinued the consumer dispute option on April 24, 2017, so the
    "Consumer disputed?" field is NOT usable for 2019-2026. Outcomes used here:
      log_n   : log(1 + complaints received in the firm-month)
      timely  : share of complaints with "Timely response?" == Yes
      relief  : share closed with monetary or non-monetary relief
"""
import argparse
import os
import re
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------------------------------------------------------------------
# 1. FOMC target-rate changes (basis points). VERIFY against
#    https://www.federalreserve.gov/monetarypolicy/openmarket.htm and append any
#    2026 decisions before running the final analysis.
# ---------------------------------------------------------------------------
FOMC_CHANGES_BP = [
    ("2019-07-31", -25), ("2019-09-18", -25), ("2019-10-30", -25),
    ("2020-03-03", -50), ("2020-03-15", -100),
    ("2022-03-16", 25), ("2022-05-04", 50), ("2022-06-15", 75),
    ("2022-07-27", 75), ("2022-09-21", 75), ("2022-11-02", 75),
    ("2022-12-14", 50), ("2023-02-01", 25), ("2023-03-22", 25),
    ("2023-05-03", 25), ("2023-07-26", 25),
    ("2024-09-18", -50), ("2024-11-07", -25), ("2024-12-18", -25),
    ("2025-09-17", -25), ("2025-10-29", -25), ("2025-12-10", -25),
    ("2026-09-16", 25),   # first hike since 2023 (target range to 3.75-4.00%)
]
EVENTS = pd.DataFrame(FOMC_CHANGES_BP, columns=["date", "bp"])
EVENTS["date"] = pd.to_datetime(EVENTS["date"])
EVENTS["month"] = EVENTS["date"].dt.to_period("M").dt.to_timestamp()
EVENTS["direction"] = np.where(EVENTS["bp"] > 0, "hike", "cut")

# ---------------------------------------------------------------------------
# 2. Company taxonomy: label -> (group, regex on UPPER-CASED CFPB company name).
#    Document and extend this list (CB Insights, FDIC charter status).
# ---------------------------------------------------------------------------
TAXONOMY = {
    # fintech / non-deposit lenders and payment platforms
    "SoFi":            ("fintech", r"\bSOFI\b|SOCIAL FINANCE"),
    "Affirm":          ("fintech", r"\bAFFIRM\b"),
    "Upstart":         ("fintech", r"UPSTART"),
    "LendingClub":     ("fintech", r"LENDINGCLUB|LENDING CLUB"),
    "Prosper":         ("fintech", r"PROSPER FUNDING|PROSPER MARKETPLACE"),
    "Avant":           ("fintech", r"\bAVANT\b"),
    "OppFi":           ("fintech", r"OPPORTUNITY FINANCIAL|OPPLOANS|\bOPPFI\b"),
    "Oportun":         ("fintech", r"OPORTUN"),
    "Klarna":          ("fintech", r"KLARNA"),
    "Afterpay":        ("fintech", r"AFTERPAY"),
    "Chime":           ("fintech", r"\bCHIME\b"),
    "Dave":            ("fintech", r"\bDAVE, INC"),
    "MoneyLion":       ("fintech", r"MONEYLION"),
    "Marlette":        ("fintech", r"MARLETTE|BEST EGG"),
    "Earnin":          ("fintech", r"EARNIN\b|ACTIVEHOURS"),
    "Brigit":          ("fintech", r"BRIGIT"),
    "PayPal":          ("fintech", r"PAYPAL"),
    "Block":           ("fintech", r"BLOCK, INC|SQUARE, INC|CASH APP"),
    # traditional deposit-funded banks
    "JPMorgan":        ("bank", r"JPMORGAN"),
    "BankOfAmerica":   ("bank", r"BANK OF AMERICA"),
    "WellsFargo":      ("bank", r"WELLS FARGO"),
    "Citi":            ("bank", r"CITIBANK|CITIGROUP"),
    "CapitalOne":      ("bank", r"CAPITAL ONE"),
    "USBank":          ("bank", r"U\.?S\.? BANCORP|U\.?S\.? BANK"),
    "PNC":             ("bank", r"\bPNC\b"),
    "Truist":          ("bank", r"TRUIST"),
    "TDBank":          ("bank", r"\bTD BANK|TD BANKNORTH"),
    "Ally":            ("bank", r"ALLY FINANCIAL"),
    "Synchrony":       ("bank", r"SYNCHRONY"),
    "Discover":        ("bank", r"DISCOVER BANK|DISCOVER FINANCIAL"),
}
# Fintechs that now hold, or partner for, a bank charter: dropped in robustness.
HYBRID = {"LendingClub", "SoFi", "Block"}
# Fintech labels that are payment/neobank/earned-wage platforms rather than lenders.
NON_LENDER = {"PayPal", "Chime", "Block", "Dave", "Earnin", "Brigit"}

PRODUCT_REGEX = r"loan|credit card|prepaid|money transfer|checking or savings|buy now"
PERSONAL_LOAN_REGEX = r"personal loan|payday loan|consumer loan|title loan|advance loan"
RAW_COLS = ["Date received", "Product", "Company",
            "Timely response?", "Company response to consumer"]
OUTCOMES = ["log_n", "timely", "relief"]
FED_DGS2_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS2"

_COMPILED = {k: (g, re.compile(rx)) for k, (g, rx) in TAXONOMY.items()}


def classify(name):
    """Return (firm_label, group) or (None, None)."""
    up = str(name).upper()
    for label, (group, rx) in _COMPILED.items():
        if rx.search(up):
            return label, group
    return None, None


# ---------------------------------------------------------------------------
# 3. Data loading and panel construction
# ---------------------------------------------------------------------------
def load_cfpb(path, product_regex=PRODUCT_REGEX):
    """Read the CFPB file in chunks; return (matched complaints, sample counts)."""
    parts, cache = [], {}
    c = dict(rows_in_file=0, rows_lending_payment_products=0, rows_matched_to_firms=0)
    fmin, fmax = pd.Timestamp.max, pd.Timestamp.min
    for ch in pd.read_csv(path, usecols=RAW_COLS, chunksize=500_000, low_memory=False):
        c["rows_in_file"] += len(ch)
        dts = pd.to_datetime(ch["Date received"], errors="coerce")
        if dts.notna().any():
            fmin, fmax = min(fmin, dts.min()), max(fmax, dts.max())
        ch = ch[ch["Product"].fillna("").str.contains(product_regex, case=False, regex=True)]
        c["rows_lending_payment_products"] += len(ch)
        for nm in ch["Company"].unique():
            if nm not in cache:
                cache[nm] = classify(nm)
        lab = ch["Company"].map(cache)
        ch = ch.assign(firm=lab.map(lambda t: t[0]), group=lab.map(lambda t: t[1]))
        ch = ch.dropna(subset=["firm"])
        c["rows_matched_to_firms"] += len(ch)
        parts.append(ch)
    raw = pd.concat(parts, ignore_index=True)
    raw["Date received"] = pd.to_datetime(raw["Date received"])
    # drop the final month if the file ends before that month is complete
    if fmax != fmax + pd.offsets.MonthEnd(0):
        cut = fmax.to_period("M").to_timestamp()
        c["rows_dropped_partial_month"] = int((raw["Date received"] >= cut).sum())
        raw = raw[raw["Date received"] < cut].copy()
    c["file_first_date"], c["file_last_date"] = fmin.date(), fmax.date()
    return raw, c


def monthly_rate_series(end, w=6):
    idx = pd.date_range("2018-01-01", end, freq="MS")
    ch = (EVENTS.groupby("month")["bp"].sum().reindex(idx, fill_value=0)) / 100.0  # pp
    up, dn = ch.clip(lower=0), (-ch.clip(upper=0))
    out = pd.DataFrame({
        "cum": ch.rolling(w, min_periods=1).sum(),   # net change, trailing w months (pp)
        "up": up.rolling(w, min_periods=1).sum(),    # cumulative hikes, trailing w months
        "dn": dn.rolling(w, min_periods=1).sum(),    # cumulative cuts (abs), trailing w months
    })
    out.index.name = "month"
    return out.reset_index()


def load_dgs2(src, w=6):
    """Trailing w-month change in the monthly-average 2-year Treasury yield (pp)."""
    df = pd.read_csv(src)
    dcol, vcol = df.columns[0], df.columns[1]
    df[dcol] = pd.to_datetime(df[dcol])
    df[vcol] = pd.to_numeric(df[vcol], errors="coerce")
    m = df.set_index(dcol)[vcol].resample("MS").mean()
    out = (m - m.shift(w)).rename("dy2").reset_index()
    out.columns = ["month", "dy2"]
    return out


def build_panel(raw, w=6, dy2=None):
    d = raw.copy()
    d["month"] = d["Date received"].dt.to_period("M").dt.to_timestamp()
    d["timely"] = (d["Timely response?"] == "Yes").astype(float)
    resp = d["Company response to consumer"].fillna("")
    d["relief"] = resp.isin(["Closed with monetary relief",
                             "Closed with non-monetary relief"]).astype(float)
    g = (d.groupby(["firm", "group", "month"])
           .agg(n=("timely", "size"), timely=("timely", "mean"), relief=("relief", "mean"))
           .reset_index())
    months = pd.date_range(g["month"].min(), g["month"].max(), freq="MS")
    pieces = []
    for (firm, group), sub in g.groupby(["firm", "group"]):
        idx = months[months >= sub["month"].min()]      # from the firm's first complaint
        s = sub.set_index("month").reindex(idx)
        s["firm"], s["group"] = firm, group
        s["n"] = s["n"].fillna(0)
        pieces.append(s.rename_axis("month").reset_index())
    p = pd.concat(pieces, ignore_index=True)
    p["fintech"] = (p["group"] == "fintech").astype(int)
    p["log_n"] = np.log1p(p["n"])
    p = p.merge(monthly_rate_series(months.max(), w), on="month", how="left")
    p["fx_net"] = p["fintech"] * p["cum"]
    p["fx_up"] = p["fintech"] * p["up"]
    p["fx_dn"] = p["fintech"] * p["dn"]
    if dy2 is not None:
        p = p.merge(dy2, on="month", how="left")
        p["fx_dy2"] = p["fintech"] * p["dy2"]
    return p


# ---------------------------------------------------------------------------
# 4. Fixed-effects OLS, firm-clustered SEs (CR1), wild cluster bootstrap-t
# ---------------------------------------------------------------------------
def _design(df, y, regressors, fes, cluster="firm"):
    d = df.dropna(subset=[y] + regressors).reset_index(drop=True)
    order = np.argsort(pd.factorize(d[cluster])[0], kind="stable")   # rows grouped by cluster
    d = d.iloc[order].reset_index(drop=True)
    blocks = [np.ones((len(d), 1)), d[regressors].astype(float).to_numpy()]
    for fe in fes:
        blocks.append(pd.get_dummies(d[fe], drop_first=True).astype(float).to_numpy())
    X = np.hstack(blocks)
    Y = d[y].astype(float).to_numpy()
    g = pd.factorize(d[cluster])[0]
    starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    return X, Y, g, starts


def fe_ols(df, y, regressors, fes, cluster="firm"):
    X, Y, g, starts = _design(df, y, regressors, fes, cluster)
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ (X.T @ Y)
    u = Y - X @ b
    G = g.max() + 1
    S = np.add.reduceat(X * u[:, None], starts, axis=0)
    n, rank = len(Y), np.linalg.matrix_rank(X)
    c = (G / (G - 1)) * ((n - 1) / (n - rank))
    V = c * XtX_inv @ (S.T @ S) @ XtX_inv
    k = len(regressors)
    coef, se = b[1:1 + k], np.sqrt(np.diag(V)[1:1 + k])
    pval = 2 * stats.t.sf(np.abs(coef / se), df=G - 1)
    return {"names": regressors, "coef": coef, "se": se, "p": pval,
            "V": V[1:1 + k, 1:1 + k], "n": n, "clusters": G}


def wald_p(res, names):
    idx = [res["names"].index(nm) for nm in names]
    b, V = res["coef"][idx], res["V"][np.ix_(idx, idx)]
    q = len(idx)
    F = float(b @ np.linalg.pinv(V) @ b) / q
    return F, float(stats.f.sf(F, q, res["clusters"] - 1))


def wild_p(df, y, regressors, fes, term, reps=999, seed=0, cluster="firm"):
    """Wild cluster bootstrap-t p value for one coefficient, null imposed."""
    X, Y, g, starts = _design(df, y, regressors, fes, cluster)
    j = 1 + regressors.index(term)
    G = g.max() + 1
    XtX_inv = np.linalg.pinv(X.T @ X)
    n, rank = len(Y), np.linalg.matrix_rank(X)
    c = (G / (G - 1)) * ((n - 1) / (n - rank))

    def tstat(Yv):
        b = XtX_inv @ (X.T @ Yv)
        u = Yv - X @ b
        S = np.add.reduceat(X * u[:, None], starts, axis=0)
        V = c * XtX_inv @ (S.T @ S) @ XtX_inv
        return b[j] / np.sqrt(V[j, j])

    t0 = tstat(Y)
    X0 = np.delete(X, j, axis=1)
    fit0 = X0 @ np.linalg.lstsq(X0, Y, rcond=None)[0]
    u0 = Y - fit0
    rng = np.random.default_rng(seed)
    ts = np.empty(reps)
    for r in range(reps):
        w = rng.choice([-1.0, 1.0], size=G)[g]
        ts[r] = tstat(fit0 + w * u0)
    return float(np.mean(np.abs(ts) >= abs(t0)))


# ---------------------------------------------------------------------------
# 5. Analyses
# ---------------------------------------------------------------------------
def sample_tables(raw, p, counts, outdir):
    c = dict(counts)
    c["rows_fintech"] = int((raw.group == "fintech").sum())
    c["rows_bank"] = int((raw.group == "bank").sum())
    c["sample_first_date"] = raw["Date received"].min().date()
    c["sample_last_date"] = raw["Date received"].max().date()
    c["firms_fintech"] = int(raw[raw.group == "fintech"].firm.nunique())
    c["firms_bank"] = int(raw[raw.group == "bank"].firm.nunique())
    c["panel_firm_months"] = len(p)
    cnt = pd.Series(c, name="value").to_frame()
    cnt.to_csv(os.path.join(outdir, "table0_sample_counts.csv"))

    # Table 1
    r = raw.assign(_t=(raw["Timely response?"] == "Yes").astype(float),
                   _r=raw["Company response to consumer"].isin(
                       ["Closed with monetary relief",
                        "Closed with non-monetary relief"]).astype(float))
    pp = pd.concat([p, p.assign(group="all")])
    rr = pd.concat([r, r.assign(group="all")])
    t = pp.groupby("group").agg(
        firms=("firm", "nunique"), firm_months=("n", "size"),
        total_complaints=("n", "sum"), mean_monthly_n=("n", "mean"),
        median_monthly_n=("n", "median"),
        timely_rate=("timely", "mean"), relief_rate=("relief", "mean"))
    w = rr.groupby("group").agg(timely_rate_complaint_weighted=("_t", "mean"),
                                relief_rate_complaint_weighted=("_r", "mean"))
    t = t.join(w).round(3).loc[["fintech", "bank", "all"]]
    t.to_csv(os.path.join(outdir, "table1_descriptives.csv"))

    # Appendix: firm table (includes taxonomy labels with no complaints)
    ft = r.groupby(["group", "firm"]).agg(
        complaints=("_t", "size"), first_complaint=("Date received", "min"),
        last_complaint=("Date received", "max"),
        timely_rate=("_t", "mean"), relief_rate=("_r", "mean")).reset_index()
    missing = [dict(group=g, firm=k, complaints=0) for k, (g, _) in TAXONOMY.items()
               if k not in set(ft.firm)]
    ft = pd.concat([ft, pd.DataFrame(missing)], ignore_index=True)
    ft["hybrid"] = ft.firm.isin(HYBRID)
    ft["non_lender"] = ft.firm.isin(NON_LENDER)
    ft = ft.sort_values(["group", "complaints"], ascending=[True, False])
    ft[["timely_rate", "relief_rate"]] = ft[["timely_rate", "relief_rate"]].round(3)
    ft.to_csv(os.path.join(outdir, "appendix_firm_table.csv"), index=False)
    EVENTS[["date", "bp", "direction"]].to_csv(
        os.path.join(outdir, "appendix_fomc_events.csv"), index=False)

    # Figure 1
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for grp, col in [("fintech", "#B85042"), ("bank", "#1E2761")]:
        s = p[p.group == grp].groupby("month")["n"].mean()
        ax.plot(s.index, s.values, label=grp.title(), color=col)
    for _, e in EVENTS.iterrows():
        ax.axvline(e["date"], color="#B85042" if e["bp"] > 0 else "#5A8F7B",
                   alpha=0.25, lw=1)
    ax.set_yscale("log")
    ax.set_ylabel("Mean complaints per firm-month (log scale)")
    ax.set_title("Complaints by group; vertical lines = FOMC rate changes\n"
                 "(red = hike, green = cut)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "figure1_raw_series.png"), dpi=200)
    plt.close(fig)
    return cnt, t


def panel_rows(p, variant, reps, specs=None, trends=False, seed=0):
    d = p.copy()
    extra = []
    if trends:
        d["t"] = (d.month.dt.year - 2018) * 12 + d.month.dt.month
        for f in d.firm.unique():
            nm = "tr_" + f
            d[nm] = d["t"] * (d.firm == f).astype(float)
            extra.append(nm)
    specs = specs or [("net", ["fx_net"]), ("asymmetric", ["fx_up", "fx_dn"])]
    rows = []
    for y in OUTCOMES:
        for spec, regs in specs:
            allregs = regs + extra
            r = fe_ols(d, y, allregs, ["firm", "month"])
            for term in regs:
                i = r["names"].index(term)
                wp = (wild_p(d, y, allregs, ["firm", "month"], term, reps, seed)
                      if reps > 0 else np.nan)
                rows.append(dict(variant=variant, outcome=y, spec=spec, term=term,
                                 coef=r["coef"][i], se=r["se"][i], p=r["p"][i],
                                 wild_p=wp, n=r["n"], clusters=r["clusters"]))
    return rows


def panel_regressions(p, outdir, reps):
    out = pd.DataFrame(panel_rows(p, "baseline", reps)).round(4)
    out.to_csv(os.path.join(outdir, "table2_panel_regressions.csv"), index=False)
    return out


def robustness(raw, p, outdir, reps, dy2):
    rows = []
    variants = [
        ("firm_specific_trends", p, dict(trends=True)),
        ("drop_2020", p[p.month.dt.year != 2020], {}),
        ("no_hybrids", p[~p.firm.isin(HYBRID)], {}),
        ("lenders_only", p[~p.firm.isin(NON_LENDER)], {}),
        ("exposure_3m", build_panel(raw, w=3), {}),
        ("exposure_12m", build_panel(raw, w=12), {}),
    ]
    pl = raw[raw["Product"].fillna("").str.contains(PERSONAL_LOAN_REGEX, case=False, regex=True)]
    if len(pl):
        ppl = build_panel(pl)
        if ppl.groupby("group").firm.nunique().min() >= 2:
            variants.append(("personal_loans_only", ppl, {}))
        else:
            print("  [skip] personal_loans_only: fewer than 2 firms in a group")
    if dy2 is not None:
        variants.append(("market_2y_yield", build_panel(raw, dy2=dy2),
                         dict(specs=[("market_2y", ["fx_dy2"])])))
    for name, panel, kw in variants:
        print(f"  running robustness variant: {name}")
        rows += panel_rows(panel, name, reps, **kw)
    out = pd.DataFrame(rows).round(4)
    out.to_csv(os.path.join(outdir, "table5_robustness.csv"), index=False)
    return out


def stacked_did(p, direction, k, y):
    ev = EVENTS[EVENTS.direction == direction].drop_duplicates("month")
    wins = []
    for eid, e in enumerate(ev["month"]):
        w = p[(p.month >= e - pd.DateOffset(months=k)) &
              (p.month <= e + pd.DateOffset(months=k - 1))].copy()
        w["post"] = (w.month >= e).astype(int)
        if w["post"].nunique() < 2:
            continue
        w["eid"] = eid
        wins.append(w)
    s = pd.concat(wins, ignore_index=True)
    s["fin_post"] = s["fintech"] * s["post"]
    s["fe_firm_event"] = s["firm"] + "_" + s["eid"].astype(str)
    s["fe_event_post"] = s["eid"].astype(str) + "_" + s["post"].astype(str)
    r = fe_ols(s, y, ["fin_post"], ["fe_firm_event", "fe_event_post"])
    return dict(direction=direction, window_months=k, outcome=y, events=s["eid"].nunique(),
                beta1=r["coef"][0], se=r["se"][0], p=r["p"][0], n=r["n"],
                clusters=r["clusters"])


def stacked_tables(p, outdir, drop_hybrid=False):
    q = p[~p.firm.isin(HYBRID)] if drop_hybrid else p
    rows = [stacked_did(q, d, k, y)
            for d in ("hike", "cut") for k in (1, 2, 3) for y in OUTCOMES]
    out = pd.DataFrame(rows).round(4)
    name = "table3b_stacked_did_no_hybrids.csv" if drop_hybrid else "table3_stacked_did.csv"
    out.to_csv(os.path.join(outdir, name), index=False)
    return out


def event_study(p, outdir, anchor, tag, fig_name, lo=-6, hi=6, y="log_n"):
    a = pd.Timestamp(anchor)
    d = p[(p.month >= a + pd.DateOffset(months=lo)) &
          (p.month <= a + pd.DateOffset(months=hi))].copy()
    d["rel"] = (d.month.dt.year - a.year) * 12 + d.month.dt.month - a.month
    names = {}
    for k in range(lo, hi + 1):
        if k == -1:
            continue
        nm = f"fr_{'m' if k < 0 else 'p'}{abs(k)}"
        d[nm] = ((d.rel == k) & (d.fintech == 1)).astype(int)
        names[k] = nm
    r = fe_ols(d, y, list(names.values()), ["firm", "month"])
    pre = [nm for k, nm in names.items() if k < 0]
    F, pF = wald_p(r, pre)
    coefs = pd.DataFrame({"rel_month": list(names.keys()), "coef": r["coef"], "se": r["se"]})
    coefs.loc[len(coefs)] = [-1, 0.0, 0.0]
    coefs = coefs.sort_values("rel_month")
    coefs.to_csv(os.path.join(outdir, f"event_study_{tag}_coefs.csv"), index=False)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.errorbar(coefs.rel_month, coefs.coef, yerr=1.96 * coefs.se, fmt="o-",
                color="#1E2761", capsize=3)
    ax.axhline(0, color="grey", lw=0.8)
    ax.axvline(-0.5, color="#B85042", ls="--", lw=1)
    ax.set_xlabel(f"Months relative to {a.strftime('%b %Y')}; reference = -1")
    ax.set_ylabel("Fintech minus bank, log(1+complaints)")
    ax.set_title(f"Event study around {a.strftime('%b %Y')} "
                 f"(pre-trend joint test: F={F:.2f}, p={pF:.3f})")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, fig_name), dpi=200)
    plt.close(fig)
    return F, pF


def firm_month_matrix(p, y="log_n"):
    M = p.pivot(index="firm", columns="month", values=y)
    fin = p.drop_duplicates("firm").set_index("firm")["fintech"].reindex(M.index).to_numpy()
    return M.to_numpy(), fin, list(M.columns)


def simple_did(arr, fin, i, k):
    """DiD of group-mean firm changes; i = column index of the event month."""
    pre = np.nanmean(arr[:, i - k:i], axis=1)
    post = np.nanmean(arr[:, i:i + k], axis=1)
    d = post - pre
    ok = ~np.isnan(d)
    if fin[ok].min() == fin[ok].max():
        return np.nan
    return d[ok & (fin == 1)].mean() - d[ok & (fin == 0)].mean()


def placebo(p, outdir, k=3, draws=1000, seed=42):
    rng = np.random.default_rng(seed)
    arr, fin, cols = firm_month_matrix(p)
    pos = {m: j for j, m in enumerate(cols)}
    valid = [j for j in range(k, len(cols) - k + 1)]
    real_j = [pos[m] for m in EVENTS["month"].unique() if m in pos]
    elig = [j for j in valid if all(abs(j - r) > k for r in real_j)]
    rows = []
    for direction in ("hike", "cut"):
        em = [pos[m] for m in EVENTS[EVENTS.direction == direction]["month"].drop_duplicates()
              if m in pos and pos[m] in valid]
        actual = np.nanmean([simple_did(arr, fin, j, k) for j in em])
        null = np.array([np.nanmean([simple_did(arr, fin, j, k)
                                     for j in rng.choice(elig, size=len(em), replace=False)])
                         for _ in range(draws)])
        rows.append(dict(direction=direction, events=len(em), actual_mean_did=actual,
                         placebo_mean=np.nanmean(null), placebo_sd=np.nanstd(null),
                         perm_p_two_sided=float(np.mean(np.abs(null - null.mean())
                                                        >= abs(actual - null.mean())))))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(os.path.join(outdir, "table4_placebo.csv"), index=False)
    return out


# ---------------------------------------------------------------------------
# 6. Synthetic data (pipeline self-test ONLY)
# ---------------------------------------------------------------------------
def make_synthetic(seed=1, planted=0.15):
    rng = np.random.default_rng(seed)
    fin = ["SoFi Technologies", "Affirm, Inc.", "Upstart Network", "Prosper Funding LLC",
           "Avant, LLC", "Oportun, Inc.", "Klarna Bank AB", "MoneyLion Inc."]
    bnk = ["JPMORGAN CHASE & CO.", "BANK OF AMERICA, NATIONAL ASSOCIATION",
           "WELLS FARGO & COMPANY", "Citibank, N.A.", "CAPITAL ONE FINANCIAL CORPORATION",
           "PNC Bank N.A.", "TRUIST FINANCIAL CORPORATION", "TD BANK US HOLDING COMPANY"]
    months = pd.date_range("2019-01-01", "2025-12-01", freq="MS")
    rate = monthly_rate_series(months.max()).set_index("month").loc[months]
    rows = []
    for i, nm in enumerate(fin + bnk):
        is_fin = i < len(fin)
        base = rng.uniform(15, 40) if is_fin else rng.uniform(120, 300)
        for j, m in enumerate(months):
            trend = 1 + 0.004 * j
            lam = base * trend * np.exp((planted * rate.loc[m, "up"] if is_fin else 0)
                                        + rng.normal(0, 0.05))
            n = rng.poisson(lam)
            p_timely = 0.99 - (0.01 * rate.loc[m, "up"] if is_fin else 0)
            days = rng.integers(0, 28, size=n)
            rows.append(pd.DataFrame({
                "Date received": m + pd.to_timedelta(days, unit="D"),
                "Product": rng.choice(["Payday loan, title loan, or personal loan",
                                       "Credit card or prepaid card"], size=n),
                "Company": nm,
                "Timely response?": np.where(rng.random(n) < p_timely, "Yes", "No"),
                "Company response to consumer": rng.choice(
                    ["Closed with explanation", "Closed with monetary relief",
                     "Closed with non-monetary relief", "Closed without relief"],
                    size=n, p=[0.6, 0.1, 0.1, 0.2]),
            }))
    raw = pd.concat(rows, ignore_index=True)
    raw[["firm", "group"]] = raw["Company"].map(classify).apply(pd.Series)
    counts = dict(rows_in_file=len(raw), rows_lending_payment_products=len(raw),
                  rows_matched_to_firms=len(raw),
                  file_first_date=raw["Date received"].min().date(),
                  file_last_date=raw["Date received"].max().date())
    return raw, counts


def fmt(df):
    """Compact printable version: coef (se) [p | wild p]."""
    d = df.copy()
    d["est"] = d.apply(lambda r: f"{r.coef:.4f} ({r.se:.4f})", axis=1)
    return d[["variant", "outcome", "spec", "term", "est", "p", "wild_p", "n", "clusters"]]


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfpb", help="path to CFPB complaints CSV or .zip")
    ap.add_argument("--synthetic", action="store_true",
                    help="run on simulated data to test the pipeline")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--dgs2", default=None, help="FRED DGS2 CSV path or URL")
    ap.add_argument("--reps", type=int, default=999, help="wild bootstrap replications")
    ap.add_argument("--no-save-filtered", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)

    if a.synthetic:
        print("*** SYNTHETIC DATA: pipeline test only, not research results ***")
        raw, counts = make_synthetic()
    elif a.cfpb:
        raw, counts = load_cfpb(a.cfpb)
    else:
        ap.error("provide --cfpb PATH or --synthetic")

    if not a.no_save_filtered:
        raw.to_csv(os.path.join(a.outdir, "complaints_filtered.csv.gz"), index=False)

    dy2 = None
    src = a.dgs2 or (None if a.synthetic else FED_DGS2_URL)
    if src:
        try:
            dy2 = load_dgs2(src)
            print(f"Loaded 2-year Treasury yield from {src}")
        except Exception as e:  # network or format problem: skip, do not fail
            print(f"[skip] market-rate robustness: could not load {src} ({type(e).__name__})")

    p = build_panel(raw, dy2=dy2)
    p.to_csv(os.path.join(a.outdir, "firm_month_panel.csv"), index=False)

    cnt, t1 = sample_tables(raw, p, counts, a.outdir)
    print("\nTable 0: sample counts\n", cnt.to_string())
    print("\nTable 1: descriptives\n", t1.to_string())
    print("\nTable 2: panel regressions (fintech x trailing-6-month rate change)\n",
          panel_regressions(p, a.outdir, a.reps).drop(columns=[]).to_string(index=False))
    print("\nTable 3: stacked event-window DiD\n",
          stacked_tables(p, a.outdir).to_string(index=False))
    print("\nTable 3b: stacked DiD without hybrid firms\n",
          stacked_tables(p, a.outdir, drop_hybrid=True).to_string(index=False))
    F, pF = event_study(p, a.outdir, "2022-03-01", "2022", "figure2_event_study.png")
    print(f"\nEvent study (Mar 2022 first hike): pre-trend joint F={F:.3f}, p={pF:.3f}")
    F2, pF2 = event_study(p, a.outdir, "2024-09-01", "2024", "figure3_event_study_2024.png")
    print(f"Event study (Sep 2024 first cut): pre-trend joint F={F2:.3f}, p={pF2:.3f}")
    print("\nTable 4: placebo (permutation) test\n", placebo(p, a.outdir).to_string(index=False))
    print("\nTable 5: robustness (panel model; coef (se), clustered p, wild-bootstrap p)")
    print(fmt(robustness(raw, p, a.outdir, a.reps, dy2)).to_string(index=False))
    print(f"\nOutputs written to {a.outdir}/")


if __name__ == "__main__":
    main()
