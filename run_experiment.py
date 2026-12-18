"""
Study 02 - Machine Learning for Network Intrusion Detection
Reproducible experiment on the official UNSW-NB15 train/test partitions.

Usage:
    python run_experiment.py --data ../unsw --out results

Outputs (in --out):
    metrics.csv            one row per model and seed
    metrics_summary.csv    mean and std across seeds
    per_category.csv       detection rate per attack category
    ablation.csv           Random Forest with and without TTL features
    stump.csv              single-feature baseline
    environment.json       library versions and dataset hashes
"""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingClassifier, IsolationForest,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

CATEGORICAL = ["proto", "service", "state"]
DROP = ["id", "attack_cat", "label"]
TTL_FEATURES = ["sttl", "dttl", "ct_state_ttl"]
SEEDS = [0, 1, 2]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(data_dir):
    train = pd.read_csv(Path(data_dir) / "UNSW_NB15_training-set.csv", encoding="utf-8-sig")
    test = pd.read_csv(Path(data_dir) / "UNSW_NB15_testing-set.csv", encoding="utf-8-sig")
    for df in (train, test):
        df["attack_cat"] = df["attack_cat"].astype(str).str.strip()
    return train, test


def log1p_clip(x):
    """Log-scale heavy-tailed counters; negative values (none expected) are clipped to 0."""
    return np.log1p(np.clip(x, 0, None))


def preprocessor(numeric, scale):
    num = Pipeline([
        ("log", FunctionTransformer(log1p_clip, feature_names_out="one-to-one")),
        ("scale", StandardScaler() if scale else "passthrough"),
    ])
    cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50,
                        sparse_output=False)
    return ColumnTransformer([("num", num, numeric), ("cat", cat, CATEGORICAL)])


def scores(y, pred, score):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": (tp + tn) / len(y),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "fpr": fp / (fp + tn),
        "roc_auc": roc_auc_score(y, score),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def models(numeric, seed):
    return {
        "Logistic Regression": Pipeline([
            ("prep", preprocessor(numeric, scale=True)),
            ("clf", LogisticRegression(max_iter=2000, random_state=seed)),
        ]),
        "Random Forest": Pipeline([
            ("prep", preprocessor(numeric, scale=False)),
            ("clf", RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed)),
        ]),
        "Gradient Boosting": Pipeline([
            ("prep", preprocessor(numeric, scale=False)),
            ("clf", HistGradientBoostingClassifier(random_state=seed)),
        ]),
    }


def run_isolation_forest(train, test, numeric, seed):
    """Unsupervised anomaly detection: fitted on normal training traffic only.
    The decision threshold is set so that 5 % of normal training flows are flagged."""
    normal = train[train.label == 0]
    prep = preprocessor(numeric, scale=True).fit(normal)
    iso = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1)
    t0 = time.perf_counter()
    iso.fit(prep.transform(normal))
    fit_s = time.perf_counter() - t0
    threshold = np.quantile(-iso.score_samples(prep.transform(normal)), 0.95)
    t0 = time.perf_counter()
    score = -iso.score_samples(prep.transform(test))
    pred_s = time.perf_counter() - t0
    pred = (score > threshold).astype(int)
    return pred, score, fit_s, pred_s


def per_category(test, pred, model, seed):
    rows = []
    for cat, grp in test.groupby("attack_cat"):
        p = pred[grp.index]
        rows.append({"model": model, "seed": seed, "attack_cat": cat, "n": len(grp),
                     "flagged_rate": float(p.mean())})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../unsw")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train, test = load(args.data)
    numeric = [c for c in train.columns if c not in DROP + CATEGORICAL]
    X_tr, y_tr = train.drop(columns=DROP), train.label.values
    X_te, y_te = test.drop(columns=DROP), test.label.values

    metrics, cats = [], []
    for seed in SEEDS:
        for name, pipe in models(numeric, seed).items():
            t0 = time.perf_counter()
            pipe.fit(X_tr, y_tr)
            fit_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            score = pipe.predict_proba(X_te)[:, 1]
            pred_s = time.perf_counter() - t0
            pred = (score >= 0.5).astype(int)
            metrics.append({"model": name, "seed": seed, **scores(y_te, pred, score),
                            "fit_s": fit_s, "predict_s": pred_s})
            cats += per_category(test, pred, name, seed)
            print(f"seed {seed} {name}: F1={metrics[-1]['f1']:.4f}", flush=True)

        pred, score, fit_s, pred_s = run_isolation_forest(train, X_te, numeric, seed)
        metrics.append({"model": "Isolation Forest", "seed": seed, **scores(y_te, pred, score),
                        "fit_s": fit_s, "predict_s": pred_s})
        cats += per_category(test, pred, "Isolation Forest", seed)
        print(f"seed {seed} Isolation Forest: F1={metrics[-1]['f1']:.4f}", flush=True)

    m = pd.DataFrame(metrics)
    m.to_csv(out / "metrics.csv", index=False)
    cols = ["accuracy", "precision", "recall", "f1", "fpr", "roc_auc", "fit_s", "predict_s"]
    m.groupby("model")[cols].agg(["mean", "std"]).to_csv(out / "metrics_summary.csv")
    c = pd.DataFrame(cats)
    c.groupby(["model", "attack_cat", "n"]).flagged_rate.mean().reset_index().to_csv(
        out / "per_category.csv", index=False)

    # Ablation: does the Random Forest depend on TTL fields?
    abl = []
    num_no_ttl = [f for f in numeric if f not in TTL_FEATURES]
    for seed in SEEDS:
        for label, cols_num in (("all features", numeric), ("without TTL features", num_no_ttl)):
            pipe = Pipeline([
                ("prep", preprocessor(cols_num, scale=False)),
                ("clf", RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed)),
            ])
            pipe.fit(X_tr, y_tr)
            score = pipe.predict_proba(X_te)[:, 1]
            abl.append({"variant": label, "seed": seed,
                        **scores(y_te, (score >= 0.5).astype(int), score)})
    pd.DataFrame(abl).to_csv(out / "ablation.csv", index=False)

    # Single-feature baseline: a depth-1 decision tree on each feature, best one kept.
    best = None
    for f in numeric:
        stump = DecisionTreeClassifier(max_depth=1, random_state=0)
        stump.fit(train[[f]], y_tr)
        s = scores(y_te, stump.predict(test[[f]]), stump.predict_proba(test[[f]])[:, 1])
        if best is None or s["f1"] > best["f1"]:
            best = {"feature": f, "threshold": float(stump.tree_.threshold[0]), **s}
    pd.DataFrame([best]).to_csv(out / "stump.csv", index=False)

    env = {
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "pandas": pd.__version__, "numpy": np.__version__,
        "machine": platform.platform(),
        "train_rows": len(train), "test_rows": len(test),
        "train_attack_share": float(y_tr.mean()), "test_attack_share": float(y_te.mean()),
        "sha256": {p.name: sha256(p) for p in Path(args.data).glob("UNSW_NB15_*-set.csv")},
        "seeds": SEEDS,
    }
    (out / "environment.json").write_text(json.dumps(env, indent=2))
    print(m.groupby("model")[["precision", "recall", "f1", "fpr", "roc_auc"]].mean().round(4))


if __name__ == "__main__":
    main()
