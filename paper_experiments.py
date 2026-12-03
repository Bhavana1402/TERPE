"""
paper_experiments.py  -  computes the evaluation numbers for the TERPE paper
that pipeline.py does not produce (Tables 9, 10, 11, 12, Figure 4, CIs, seeds).

It reuses the exact code in pipeline.py, so the data preparation is identical
to the ablation study.

Run from the project folder, AFTER the data is downloaded:
    python paper_experiments.py --data data --out paper_results

Takes about 10-20 minutes on a laptop. Every CSV it writes in paper_results/
is a table you can copy into the paper.
"""
import argparse, os, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import IsolationForest
import pipeline as P


# ------------------------------------------------------------------ data (same steps as pipeline.main)
def build_day(data):
    pol = dict(P.DEFAULT_POLICY)
    root = os.path.join(data, "r4.2")
    print("loading logs ...")
    logon = P.read_events(f"{root}/logon.csv", ["id", "date", "user", "pc", "activity"])
    device = P.read_events(f"{root}/device.csv", ["id", "date", "user", "pc", "activity"])
    files = P.read_events(f"{root}/file.csv", ["id", "date", "user", "pc", "filename"])
    files["ext"] = files["filename"].str.extract(r"(\.[A-Za-z0-9]+)$")[0].str.lower().fillna("")
    prof = P.load_ldap(f"{root}/LDAP")
    labels, scen = P.load_labels(os.path.join(data, "answers"))
    print("features ...")
    ctx = P.provision(logon, device, files, prof, pol)
    lg, dv, fl = (P.annotate(logon, "logon", ctx, pol), P.annotate(device, "device", ctx, pol),
                  P.annotate(files, "file", ctx, pol))
    day = P.daily_features(lg, dv, fl, ctx)
    day = P.add_baselines(day, P.ALL_FEATS)
    day = P.add_chains(day, lg, dv, fl)
    day = P.add_policy_score(day, lg, dv, fl, pol)
    lab = labels.drop_duplicates(["user", "day"]).assign(label=1)[["user", "day", "label"]]
    day = day.merge(lab, on=["user", "day"], how="left")
    day["label"] = day["label"].fillna(0).astype(int)
    obs = (labels[labels["source"].isin(["logon", "device", "file"])].drop_duplicates(["user", "day"])
           .assign(obs_label=1)[["user", "day", "obs_label"]])
    day = day.merge(obs, on=["user", "day"], how="left")
    day["obs_label"] = day["obs_label"].fillna(0).astype(int)
    day = day.sort_values(["user", "day"]).reset_index(drop=True)
    p99f = max(np.quantile(day.loc[day.policy_raw > 0, "policy_raw"], 0.99), 1e-9) if (day.policy_raw > 0).any() else 1.0
    day["policy_norm_fixed"] = (day["policy_raw"] / p99f).clip(upper=3.0)
    rk = [r for r in pol["rules"] if "n_" + r in day.columns]
    learned = {r: float(-np.log2(max((day["n_" + r] > 0).mean(), 1e-6))) for r in rk}
    raw = sum(learned[r] * np.log1p(day["n_" + r].astype(float)) for r in rk)
    p99 = max(np.quantile(raw[raw > 0], 0.99), 1e-9) if (raw > 0).any() else 1.0
    day["policy_norm_learned"] = (raw / p99).clip(upper=3.0)
    cw = {c: (float(-np.log2(day[c].mean())) if day[c].mean() > 0 else 0.0) for c in P.CHAINS}
    cm = float(np.mean([v for v in cw.values() if v > 0])) if any(cw.values()) else 1.0
    day["chain_evidence"] = sum(day[c].astype(float) * cw[c] for c in P.CHAINS) / cm
    # total malicious user-days in the answer key (incl. web/e-mail-only days TERPE cannot see)
    all_mal = labels.drop_duplicates(["user", "day"])
    return day, pol, scen, all_mal


FULL = lambda: P.ALL_FEATS + [f + "_zself" for f in P.ALL_FEATS] + [f + "_zpeer" for f in P.ALL_FEATS]


def to_excess(s):  # same scaling as pipeline.isolation: above 95th pct, scaled by 99.9th
    thr, top = np.quantile(s, 0.95), np.quantile(s, 0.999)
    return np.clip((s - thr) / max(top - thr, 1e-9), 0, None)


# ------------------------------------------------------------------ detectors (all unsupervised, no labels)
def det_iforest(X, seed):
    return -IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(X).score_samples(X)


def det_lof(X, seed, n=20000):
    rng = np.random.default_rng(seed); Xs = StandardScaler().fit(X); Z = Xs.transform(X)
    m = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1).fit(Z[rng.choice(len(Z), min(n, len(Z)), replace=False)])
    return -m.score_samples(Z)


def det_ocsvm(X, seed, n=10000):
    rng = np.random.default_rng(seed); Z = StandardScaler().fit_transform(X)
    m = OneClassSVM(nu=0.01, gamma="scale").fit(Z[rng.choice(len(Z), min(n, len(Z)), replace=False)])
    return -m.decision_function(Z)


def det_autoencoder(X, seed, n=50000):
    rng = np.random.default_rng(seed); Z = StandardScaler().fit_transform(X)
    tr = Z[rng.choice(len(Z), min(n, len(Z)), replace=False)]
    m = MLPRegressor(hidden_layer_sizes=(16, 8, 16), max_iter=60, random_state=seed).fit(tr, tr)
    return ((m.predict(Z) - Z) ** 2).mean(axis=1)


# ------------------------------------------------------------------ metrics
def full_metrics(day, risk, alert, insiders, scen, all_mal, rng, n_boot=1000):
    d = day[["user", "day", "label", "obs_label"]].copy()
    d["risk"], d["alert"] = risk, alert
    users = d.groupby("user").agg(peak=("risk", "max"), any_alert=("alert", "any"))
    y = users.index.isin(insiders).astype(int); pk = users["peak"].values
    o = {"user_AUC": roc_auc_score(y, pk), "user_AP": average_precision_score(y, pk)}
    boot = []
    for _ in range(n_boot):
        b = rng.integers(0, len(y), len(y))
        if y[b].min() != y[b].max():
            boot.append(roc_auc_score(y[b], pk[b]))
    o["user_AUC_CI_low"], o["user_AUC_CI_high"] = np.percentile(boot, [2.5, 97.5])
    rank = users.assign(ins=y).sort_values("peak", ascending=False)
    for k in (10, 20, 50):
        o[f"P@{k}"] = rank.head(k)["ins"].mean()
    o["insiders_in_top20"] = int(rank.head(20)["ins"].sum())
    mal = d[d.label == 1].groupby("user")["day"].agg(["min", "max"])
    hit, delays, per = 0, [], {}
    for u, (s, e) in mal.iterrows():
        a = d[(d.user == u) & d.alert & (d.day >= s) & (d.day <= e + pd.Timedelta(days=7))]
        sc = int(scen.get(u, 0)); per.setdefault(sc, [0, 0]); per[sc][1] += 1
        if len(a):
            hit += 1; per[sc][0] += 1; delays.append((a.day.min() - s).days)
    o["insiders_caught"] = f"{hit}/{len(mal)}"
    o["median_delay_days"] = float(np.median(delays)) if delays else np.nan
    for sc in sorted(per):
        o[f"S{sc}_caught"] = f"{per[sc][0]}/{per[sc][1]}"
    o["normal_users_flagged"] = int((users["any_alert"] & (y == 0)).sum())
    yl, pa = d["label"].values, d["alert"].values.astype(bool)
    tp, fp = int((yl & pa).sum()), int((~yl.astype(bool) & pa).sum())
    fn, tn = int((yl.astype(bool) & ~pa).sum()), int((~yl.astype(bool) & ~pa).sum())
    o.update(TP=tp, FP=fp, FN=fn, TN=tn,
             accuracy=(tp + tn) / len(d), precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
             FPR=fp / max(fp + tn, 1), TNR=tn / max(fp + tn, 1))
    o["F1"] = 2 * o["precision"] * o["recall"] / max(o["precision"] + o["recall"], 1e-12)
    o["day_AUC_risk"] = roc_auc_score(yl, risk)
    o["malicious_days_total"] = len(all_mal)
    o["malicious_days_in_used_logs"] = int(d["obs_label"].sum())
    return o


def detection_rates(day, risk, n_total_mal):
    d = day[["label", "obs_label"]].copy(); d["risk"] = risk
    d = d.sort_values("risk", ascending=False)
    rows = []
    for b in (0.001, 0.01, 0.05, 0.10, 0.20):
        top = d.head(int(round(b * len(d))))
        rows.append({"budget": f"{b:.1%}",
                     "DR_all_malicious_days_%": 100 * top["label"].sum() / n_total_mal,
                     "DR_observable_days_%": 100 * top["obs_label"].sum() / max(d["obs_label"].sum(), 1)})
    return pd.DataFrame(rows)


def run(day, pol, ex, use_rules=True, learned=True):
    e = ex.copy()
    if use_rules:
        e = e + day["policy_norm_learned" if learned else "policy_norm_fixed"].values
        e = e + (day["chain_evidence"] if learned else day["chain_score"]).values
    risk = P.accumulate(day, e, pol["decay"])
    alert = risk >= np.quantile(risk, 1 - pol["alert_budget"])
    return risk, alert


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="paper_results")
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    day, pol, scen, all_mal = build_day(a.data)
    insiders = set(scen)
    X = day[FULL()].astype(float).values
    rng = np.random.default_rng(0)

    # ---- Table 9: swap the detector, keep everything else identical
    print("Table 9: detector comparison ...")
    dets = {"Isolation Forest (TERPE)": det_iforest, "Local Outlier Factor": det_lof,
            "One-class SVM": det_ocsvm, "Autoencoder": det_autoencoder, "No detector (rules + chains only)": None}
    t9, final = [], None
    for name, fn in dets.items():
        t = time.time()
        ex = to_excess(fn(X, 42)) if fn else np.zeros(len(day))
        risk, alert = run(day, pol, ex)
        m = full_metrics(day, risk, alert, insiders, scen, all_mal, rng)
        t9.append({"method": name, **m, "seconds": round(time.time() - t, 1)})
        print(f"  {name:36s} userAUC={m['user_AUC']:.3f} caught={m['insiders_caught']} normal_flagged={m['normal_users_flagged']}")
        if fn is det_iforest:
            final = (risk, alert, m)
    pd.DataFrame(t9).to_csv(os.path.join(a.out, "table9_detectors.csv"), index=False)

    risk, alert, m = final
    # ---- Table 10: detection rate at investigation budgets (Le & Zincir-Heywood protocol)
    print("Table 10: detection rate at budgets ...")
    t10 = detection_rates(day, risk, len(all_mal))
    t10.to_csv(os.path.join(a.out, "table10_detection_rate.csv"), index=False)
    print(t10.round(2).to_string(index=False))

    # ---- Table 11/12: Bertrand et al. protocol, at 1% budget and at their FPR (6.9%)
    print("Table 11/12: matched-FPR comparison ...")
    neg = risk[day["label"].values == 0]
    alert69 = risk >= np.quantile(neg, 1 - 0.069)  # threshold giving FPR = 6.9% on normal days
    m69 = full_metrics(day, risk, alert69, insiders, scen, all_mal, rng, n_boot=10)
    keep = ["recall", "FPR", "accuracy", "TNR", "precision", "F1", "TP", "FP", "FN", "TN"]
    t11 = pd.DataFrame([{"setting": "TERPE (1% budget)", **{k: m[k] for k in keep}},
                        {"setting": "TERPE (FPR = 6.9%)", **{k: m69[k] for k in keep}}])
    t11.to_csv(os.path.join(a.out, "table11_12_bertrand_protocol.csv"), index=False)
    print(t11.round(4).to_string(index=False))

    # ---- Figure 4: per-scenario detection
    pd.DataFrame([{"scenario": k, "caught": v} for k, v in m.items() if k.startswith("S") and "_caught" in k]) \
        .to_csv(os.path.join(a.out, "figure4_per_scenario.csv"), index=False)

    # ---- Stability: 5 random seeds of the Isolation Forest
    print("Seed stability ...")
    ss = []
    for sd in range(a.seeds):
        r, al = run(day, pol, to_excess(det_iforest(X, sd)))
        mm = full_metrics(day, r, al, insiders, scen, all_mal, np.random.default_rng(sd), n_boot=10)
        ss.append({"seed": sd, **{k: mm[k] for k in ["user_AUC", "user_AP", "P@10", "P@20", "insiders_caught",
                                                       "normal_users_flagged"]}})
    sdf = pd.DataFrame(ss)
    sdf.to_csv(os.path.join(a.out, "seed_stability.csv"), index=False)
    print(sdf.to_string(index=False))
    print("  mean +- sd  user_AUC = %.3f +- %.3f   user_AP = %.3f +- %.3f" %
          (sdf.user_AUC.mean(), sdf.user_AUC.std(), sdf.user_AP.mean(), sdf.user_AP.std()))

    # ---- summary of the final model (abstract + Table 8 numbers)
    pd.Series(m).to_csv(os.path.join(a.out, "final_model_all_metrics.csv"), header=["value"])
    print("\nFINAL MODEL (TERPE, 1% budget):")
    for k, v in m.items():
        print(f"  {k:28s} {v:.4f}" if isinstance(v, float) else f"  {k:28s} {v}")
    print(f"\ndone in {time.time() - t0:.0f}s - send the folder '{a.out}' to Claude")


if __name__ == "__main__":
    main()
