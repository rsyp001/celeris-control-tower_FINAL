"""Phase 2e: demand-correction variants, ALL scored against the SAME fixed actuals = shipped units in non-stockout months.
Non-stockout month = not a listed stockout, not a suspected-unlisted stockout, not a back-order catch-up month."""
import sys, json, time, warnings
import numpy as np
import pandas as pd
from . import experiments as E, eval_harness as H, model as M
warnings.filterwarnings("ignore")
LP = json.load(open("data/params/best_lgb.json"))["best_params"]


def variants(p):
    base = p.Units_Observed.copy()
    base = base.fillna(p.Demand_Train)                                    # missing months imputed (same for all variants)
    oneoff = p.Type == "One-off order"
    base[oneoff] = p.Expected[oneoff]                                      # one-off cap identical for all variants
    v0 = base.copy()
    v1 = v0.copy(); l = p.listed_stockout.fillna(False).values; v1[l] = p.Requested_Units[l]
    v2 = v1.copy(); u = (p.Type == "Suspected stockout (unlisted)").values; v2[u] = p.Demand_Unconstrained[u]
    v3 = p.Demand_Train.copy()                                             # current pipeline: + back-order carry-in removal
    return {"none": v0, "listed": v1, "listed+unlisted": v2, "full": v3}


def fixed_truth(p):
    bad = p.listed_stockout.fillna(False) | p.Type.isin(["Suspected stockout (unlisted)", "Backorder catch-up"])
    t = p.Units_Observed.where(~bad)
    return t


def run(name):
    p = pd.read_parquet("data/clean/panel.parquet")
    V = variants(p)[name]
    truth = fixed_truth(p)
    q = p.copy(); q["Demand_Train"] = V.values; q["Demand_Unconstrained"] = V.values
    ms = pd.read_csv("data/clean/sku_master_clean.csv"); mc = pd.read_csv("data/clean/macro_clean.csv")
    te = pd.read_csv("data/raw/test.csv"); pr = pd.read_csv("data/clean/series_profile.csv")
    d = M.Data(q, ms, mc, te, pr)
    # fixed actuals override (same for every variant)
    d.Yact = np.full_like(d.Yact, np.nan)
    t_idx = p.Date.map(M.midx).values; s_idx = np.array([d.key[k] for k in zip(p.SKU_ID, p.Region)])
    d.Yact[t_idx, s_idx] = truth.values
    for oname, o in H.ALL_ORIGINS.items():
        f = E.EXP / f"p2e_{name}_{oname}.parquet"
        if f.exists():
            continue
        t0 = time.time()
        X, P = E.make_set(d, o, max_rows=400000)
        pred = E.fit_lgb(X, params=dict(LP))(P) * P.scale.values
        out = P[["s", "t", "h"]].copy(); out["origin"] = oname; out["cand"] = pred; out["actual"] = P.actual.values
        out.to_parquet(f, index=False)
        print(f"  {name} {oname} rows {len(out)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    for n in sys.argv[1].split(","):
        print("running", n, flush=True); run(n)
