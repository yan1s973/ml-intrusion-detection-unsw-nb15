"""
Where do the false positives come from?
Trains the Random Forest (seed 0) as in run_experiment.py and breaks down its
false-positive rate on normal test flows by source TTL (sttl) group.

Usage:
    python analysis_false_positives.py --data ../unsw --out results
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from run_experiment import CATEGORICAL, DROP, load, preprocessor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../unsw")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    train, test = load(args.data)
    numeric = [c for c in train.columns if c not in DROP + CATEGORICAL]
    pipe = Pipeline([
        ("prep", preprocessor(numeric, scale=False)),
        ("clf", RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0)),
    ])
    pipe.fit(train.drop(columns=DROP), train.label)
    pred = pipe.predict(test.drop(columns=DROP))

    group = lambda s: s.map(lambda v: "62 or 254" if v in (62, 254) else "other")
    rows = []
    normal_tr = train[train.label == 0]
    normal_te = test[test.label == 0].assign(pred=pred[test.label.values == 0])
    for g in ["62 or 254", "other"]:
        te = normal_te[group(normal_te.sttl) == g]
        rows.append({
            "sttl_group": g,
            "share_of_normal_train": float((group(normal_tr.sttl) == g).mean()),
            "share_of_normal_test": float((group(normal_te.sttl) == g).mean()),
            "normal_test_flows": len(te),
            "false_positives": int(te.pred.sum()),
            "false_positive_rate": float(te.pred.mean()),
        })
    df = pd.DataFrame(rows)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(args.out) / "false_positives_by_ttl.csv", index=False)
    print(df.round(4).to_string(index=False))

    # Which non-TTL features still identify the TTL 62/254 group among normal test flows?
    # (AUC of each raw feature used alone as a score, folded so that 0.5 = no information.)
    normal = test[test.label == 0]
    target = normal.sttl.isin([62, 254]).astype(int)
    proxies = []
    for f in numeric:
        if f in ("sttl", "dttl", "ct_state_ttl"):
            continue
        auc = roc_auc_score(target, normal[f])
        proxies.append({"feature": f, "auc_vs_ttl_group": max(auc, 1 - auc)})
    proxies = pd.DataFrame(proxies).sort_values("auc_vs_ttl_group", ascending=False)
    proxies.to_csv(Path(args.out) / "ttl_proxy_features.csv", index=False)
    print(proxies.head(8).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
