from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "creditcard.csv"
OUT = ROOT / "outputs"
FIG = ROOT / "reports" / "figures"
RANDOM_STATE = 42

# Cost assumptions (scenario): missed fraud cost = transaction amount; each alert reviewed costs a fixed fee.
INVESTIGATION_COST = 10.0


def load():
    df = pd.read_csv(RAW)
    df = df.sort_values("Time").reset_index(drop=True)
    df["Amount_log"] = np.log1p(df["Amount"])
    return df


def time_split(df: pd.DataFrame, train_frac=0.7):
    cut = int(len(df) * train_frac)
    train = df.iloc[:cut].copy()
    test = df.iloc[cut:].copy()
    features = [c for c in df.columns if c not in ["Class", "Time"]]
    return train, test, features


def resample(X: pd.DataFrame, y: pd.Series, strategy: str):
    rng = np.random.default_rng(RANDOM_STATE)
    Xy = X.copy()
    Xy["__y__"] = y.values
    pos = Xy[Xy["__y__"] == 1]
    neg = Xy[Xy["__y__"] == 0]
    if strategy == "none":
        out = Xy
    elif strategy == "random_undersample":
        neg_s = neg.sample(n=len(pos), random_state=RANDOM_STATE)
        out = pd.concat([pos, neg_s], ignore_index=True)
    elif strategy == "random_oversample":
        pos_s = pos.sample(n=len(neg), replace=True, random_state=RANDOM_STATE)
        out = pd.concat([neg, pos_s], ignore_index=True)
    elif strategy == "smote_like":
        n_needed = len(neg) - len(pos)
        if n_needed <= 0:
            out = Xy
        else:
            pos_vals = pos.drop(columns="__y__").values
            idx_a = rng.integers(0, len(pos_vals), size=n_needed)
            idx_b = rng.integers(0, len(pos_vals), size=n_needed)
            gap = rng.random((n_needed, 1))
            synth = pos_vals[idx_a] + gap * (pos_vals[idx_b] - pos_vals[idx_a])
            synth_df = pd.DataFrame(synth, columns=[c for c in Xy.columns if c != "__y__"])
            synth_df["__y__"] = 1
            out = pd.concat([neg, pos, synth_df], ignore_index=True)
    else:
        raise ValueError(strategy)
    out = out.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)
    return out.drop(columns="__y__"), out["__y__"]


def fit_predict(strategy: str, X_train, y_train, X_test):
    Xr, yr = resample(X_train, y_train, strategy)
    cw = "balanced" if strategy == "none" else None
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight=cw, random_state=RANDOM_STATE, solver="lbfgs")),
    ])
    model.fit(Xr, yr)
    prob = model.predict_proba(X_test)[:, 1]
    return prob, len(Xr), int((yr == 1).sum()), int((yr == 0).sum())


def evaluate(name, prob, y_test):
    pred05 = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred05, labels=[0, 1]).ravel()
    return {
        "strategy": name,
        "roc_auc": float(roc_auc_score(y_test, prob)),
        "pr_auc": float(average_precision_score(y_test, prob)),
        "accuracy_at_0_5": float((pred05 == y_test).mean()),
        "precision_at_0_5": float(tp / (tp + fp)) if (tp + fp) else 0.0,
        "recall_at_0_5": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "alerts_at_0_5": int(tp + fp),
        "fp_at_0_5": int(fp),
        "fn_at_0_5": int(fn),
        "tp_at_0_5": int(tp),
    }


def precision_at_k(y_true, prob, amounts, ks):
    order = np.argsort(-prob)
    y = np.asarray(y_true)[order]
    a = np.asarray(amounts)[order]
    rows = []
    total_fraud = int(y.sum())
    total_fraud_amount = float(a[y == 1].sum())
    for k in ks:
        k_eff = min(k, len(y))
        top = y[:k_eff]
        tp = int(top.sum())
        fp = int(k_eff - tp)
        prec = tp / k_eff if k_eff else 0.0
        rec = tp / total_fraud if total_fraud else 0.0
        fraud_amount_captured = float(a[:k_eff][top == 1].sum())
        rows.append({
            "k": k,
            "precision_at_k": prec,
            "recall_at_k": rec,
            "alerts": k_eff,
            "true_frauds_caught": tp,
            "false_alerts": fp,
            "fraud_amount_captured": fraud_amount_captured,
            "fraud_amount_capture_rate": fraud_amount_captured / total_fraud_amount if total_fraud_amount else 0.0,
        })
    return pd.DataFrame(rows)


def cost_curve(y_true, prob, amounts, investigation_cost):
    thresholds = np.unique(np.round(np.quantile(prob, np.linspace(0, 1, 600)), 6))
    thresholds = np.unique(np.concatenate([thresholds, np.array([0.001,0.005,0.01,0.02,0.05,0.1,0.2,0.3,0.5,0.8,0.9,0.99])]))
    y = np.asarray(y_true).astype(int)
    a = np.asarray(amounts).astype(float)
    rows = []
    for t in thresholds:
        pred = (prob >= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        missed_fraud_loss = float(a[(pred == 0) & (y == 1)].sum())
        false_alarm_cost = float((tp + fp) * investigation_cost)
        total_cost = missed_fraud_loss + false_alarm_cost
        rows.append({
            "threshold": float(t),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / (tp + fp) if (tp + fp) else 0.0,
            "recall": tp / (tp + fn) if (tp + fn) else 0.0,
            "alerts": tp + fp,
            "missed_fraud_loss": missed_fraud_loss,
            "false_alarm_cost": false_alarm_cost,
            "total_cost": total_cost,
        })
    return pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)


def plot_pr(results_probs, y_test):
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, prob in results_probs.items():
        prec, rec, _ = precision_recall_curve(y_test, prob)
        ap = average_precision_score(y_test, prob)
        ax.plot(rec, prec, label=f"{name} (AP={ap:.3f})")
    base = float(np.mean(y_test))
    ax.hlines(base, 0, 1, colors="k", linestyles="--", lw=1, label=f"Baseline ({base:.4f})")
    ax.set_title("Precision-Recall Curve by Resampling Strategy")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "pr_curve_strategies.png", dpi=160)
    plt.close(fig)


def plot_cost(cost_df, best_row):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(cost_df["threshold"], cost_df["total_cost"], label="Total cost (missed fraud + alerts)", color="#c0392b")
    ax.plot(cost_df["threshold"], cost_df["missed_fraud_loss"], label="Missed fraud loss", alpha=0.8)
    ax.plot(cost_df["threshold"], cost_df["false_alarm_cost"], label="False-alarm / review cost", alpha=0.8)
    ax.axvline(best_row["threshold"], color="black", ls="--", lw=1, label=f"Min-cost threshold={best_row['threshold']:.4f}")
    ax.set_title("Cost-Sensitive Threshold")
    ax.set_xlabel("Fraud probability threshold (flag if >= t)")
    ax.set_ylabel("Cost (currency units, test set)")
    ax.set_xlim(0, 1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "cost_threshold.png", dpi=160)
    plt.close(fig)


def plot_precision_at_k(k_df):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(k_df["k"], k_df["precision_at_k"], marker="o", label="Precision@k")
    ax2 = ax.twinx()
    ax2.plot(k_df["k"], k_df["recall_at_k"], marker="s", color="#2a6f97", alpha=0.7, label="Recall@k")
    ax.set_title("Precision / Recall at Top-K Alerts")
    ax.set_xlabel("Top-k alerts reviewed")
    ax.set_ylabel("Precision@k")
    ax2.set_ylabel("Recall@k")
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(FIG / "precision_at_k.png", dpi=160)
    plt.close(fig)


def main():
    for d in [OUT, FIG]:
        d.mkdir(parents=True, exist_ok=True)

    df = load()
    train, test, features = time_split(df, train_frac=0.7)
    X_train, y_train = train[features], train["Class"].astype(int)
    X_test, y_test = test[features], test["Class"].astype(int)
    amount_test = test["Amount"]

    strategies = ["none", "random_undersample", "random_oversample", "smote_like"]
    labels = {
        "none": "Class-weighted (no resampling)",
        "random_undersample": "Random undersample",
        "random_oversample": "Random oversample",
        "smote_like": "SMOTE-like oversample",
    }

    metrics_rows = []
    probs = {}
    for s in strategies:
        prob, n_train, n_pos, n_neg = fit_predict(s, X_train, y_train, X_test)
        name = labels[s]
        probs[name] = prob
        row = evaluate(name, prob, y_test)
        row["train_rows"] = n_train
        row["train_pos"] = n_pos
        row["train_neg"] = n_neg
        metrics_rows.append(row)

    metrics = pd.DataFrame(metrics_rows).sort_values("pr_auc", ascending=False)
    metrics.to_csv(OUT / "strategy_metrics.csv", index=False)
    plot_pr(probs, y_test)

    best_name = metrics.iloc[0]["strategy"]
    best_prob = probs[best_name]

    cost_df = cost_curve(y_test, best_prob, amount_test, INVESTIGATION_COST)
    cost_df.to_csv(OUT / "cost_threshold.csv", index=False)
    best_cost = cost_df.loc[cost_df["total_cost"].idxmin()].to_dict()
    plot_cost(cost_df, best_cost)
    no_alerts_row = cost_df.sort_values("threshold").iloc[-1].to_dict()

    ks = [50, 100, 200, 500, 1000, 2000, 5000]
    k_df = precision_at_k(y_test, best_prob, amount_test, ks)
    k_df.to_csv(OUT / "precision_at_k.csv", index=False)
    plot_precision_at_k(k_df)

    scored = test[["Time", "Amount", "Class"]].copy()
    scored["fraud_probability"] = best_prob
    scored = scored.sort_values("fraud_probability", ascending=False).reset_index(drop=True)
    scored.head(1000).to_csv(OUT / "top_1000_alerts.csv", index=False)

    summary = {
        "rows_total": int(len(df)),
        "frauds_total": int(df["Class"].sum()),
        "fraud_rate_total": float(df["Class"].mean()),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_frauds": int(y_train.sum()),
        "test_frauds": int(y_test.sum()),
        "test_fraud_rate": float(y_test.mean()),
        "time_split": "first 70% train / last 30% test (sorted by Time) to respect temporal ordering",
        "best_strategy": best_name,
        "best_pr_auc": float(metrics.iloc[0]["pr_auc"]),
        "best_roc_auc": float(metrics.iloc[0]["roc_auc"]),
        "investigation_cost": INVESTIGATION_COST,
        "min_cost_threshold": float(best_cost["threshold"]),
        "min_cost_total": float(best_cost["total_cost"]),
        "min_cost_missed_fraud_loss": float(best_cost["missed_fraud_loss"]),
        "min_cost_false_alarm_cost": float(best_cost["false_alarm_cost"]),
        "min_cost_precision": float(best_cost["precision"]),
        "min_cost_recall": float(best_cost["recall"]),
        "min_cost_alerts": int(best_cost["alerts"]),
        "no_alerts_loss": float(no_alerts_row["missed_fraud_loss"]),
        "precision_at_100": float(k_df[k_df["k"] == 100]["precision_at_k"].iloc[0]) if (k_df["k"] == 100).any() else None,
        "recall_at_100": float(k_df[k_df["k"] == 100]["recall_at_k"].iloc[0]) if (k_df["k"] == 100).any() else None,
        "notes": [
            "V1-V28 are PCA-anonymized; interpretability and feature leakage are limited by the source.",
            "Temporal split used (not random) to reduce leakage and expose drift.",
            "Accuracy is misleading under 0.173% fraud rate; PR-AUC and cost used instead.",
        ],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["best_strategy", "best_pr_auc", "best_roc_auc", "min_cost_threshold", "min_cost_total", "min_cost_precision", "min_cost_recall", "min_cost_alerts", "test_frauds", "test_fraud_rate"]}, indent=2))


if __name__ == "__main__":
    main()
