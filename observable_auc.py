"""
observable_auc.py - day-level AUC of TERPE's risk score R on observable malicious days.

Positives: malicious user-days that contain a logon, device or file event (312 in CERT r4.2).
Negatives: normal user-days.
Malicious days with only web/e-mail activity are left out (they are neither positive nor negative here).

Run from the project folder:   python observable_auc.py --data data
"""
import argparse
import numpy as np
from sklearn.metrics import roc_auc_score
import paper_experiments as E

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
a = ap.parse_args()

day, pol, scen, all_mal = E.build_day(a.data)
X = day[E.FULL()].astype(float).values
risk, _ = E.run(day, pol, E.to_excess(E.det_iforest(X, 42)))

y_all = day["label"].values
y_obs = day["obs_label"].values
keep = (y_obs == 1) | (y_all == 0)          # observable malicious days + normal days
print(f"day AUC, all malicious days   : {roc_auc_score(y_all, risk):.3f}   (should match 0.756)")
print(f"day AUC, observable days only : {roc_auc_score(y_obs[keep], risk[keep]):.3f}")
print(f"positives used: {int(y_obs[keep].sum())}, negatives used: {int((y_all == 0).sum())}")
