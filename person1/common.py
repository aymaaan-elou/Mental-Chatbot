"""Shared evaluation helpers. Never print or export real posts, URLs or evidence text."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax, logsumexp
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit

LABELS = ["no_risk", "mild_risk", "moderate_risk", "high_risk"]
LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}
HIGH = 3
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "person1"
MODELS = ROOT / "models" / "person1"
SEED = 42


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def read_splits():
    splits = {}
    for name in ("train", "val", "test"):
        df = pd.read_csv(ROOT / f"{name}.csv")
        required = {"id", "post", "source_url", "risk_label", "risk_evidence_spans"}
        if not required.issubset(df.columns):
            raise ValueError(f"{name}: missing required columns {required - set(df.columns)}")
        for col in ("id", "post", "source_url", "risk_label"):
            if df[col].isna().any() or df[col].astype(str).str.strip().eq("").any():
                raise ValueError(f"{name}: missing or blank required value in {col}")
        if set(df.risk_label) - set(LABELS):
            raise ValueError(f"{name}: unknown label(s)")
        if df.id.duplicated().any():
            raise ValueError(f"{name}: duplicate IDs")
        splits[name] = df
    return splits


def targets(df):
    return df.risk_label.map(LABEL_TO_ID).to_numpy(dtype=int)


def original_mask(df):
    # The dataset's documented identifier heuristic, not verified provenance.
    return ~df.id.astype(str).str.contains("aug", case=False, regex=False).to_numpy()


def digest(text):
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def evidence_present(series):
    return ~series.fillna("").astype(str).str.strip().str.lower().isin(
        ["", "[]", "{}", "null", "none", "nan"]
    )


def partition_validation(df):
    # Two disjoint source groups for temperature fitting and policy selection.
    # Select the first split that represents all classes in both halves.
    y = targets(df)
    splitter = GroupShuffleSplit(n_splits=100, test_size=0.5, random_state=SEED)
    for cal, select in splitter.split(df, y, groups=df.source_url):
        if len(set(y[cal])) == len(LABELS) and len(set(y[select])) == len(LABELS):
            assert not (set(df.iloc[cal].source_url) & set(df.iloc[select].source_url))
            return cal, select
    raise ValueError("Unable to form disjoint validation subsets containing every class.")


def fit_temperature(logits, y):
    logits = np.asarray(logits, dtype=np.float64)
    def loss(log_t):
        z = logits / np.exp(log_t)
        return float((logsumexp(z, axis=1) - z[np.arange(len(y)), y]).mean())
    opt = minimize_scalar(loss, bounds=(-4, 4), method="bounded")
    if not opt.success:
        raise RuntimeError("Temperature optimization failed.")
    return float(np.exp(opt.x))


def probabilities(logits, temperature=1.0):
    return softmax(np.asarray(logits, dtype=np.float64) / temperature, axis=1)


def predict(probs, threshold=None):
    preds = np.asarray(probs).argmax(axis=1)
    if threshold is not None:
        # Same strict > convention as the supplied classifier.
        preds = np.where(probs[:, HIGH] > threshold, HIGH, preds)
    return preds


def calibration_metrics(probs, y):
    if len(y) == 0:
        return {}
    target = np.eye(len(LABELS))[y]
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    ece = 0.0
    for i in range(10):
        lower, upper = i / 10, (i + 1) / 10
        mask = (confidence >= lower) & ((confidence < upper) if i < 9 else (confidence <= upper))
        if mask.any():
            ece += float(mask.mean() * abs(confidence[mask].mean() - correct[mask].mean()))
    return {
        "nll": float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-15, 1)).mean()),
        "multiclass_brier": float(np.square(probs - target).sum(axis=1).mean()),
        "top_label_ece_10_bins": ece,
    }


def metrics(y, pred):
    if len(y) == 0:
        return {"n": 0}
    cm = confusion_matrix(y, pred, labels=list(range(4)))
    tp = int(cm[HIGH, HIGH])
    fn = int(cm[HIGH].sum() - tp)
    fp = int(cm[:, HIGH].sum() - tp)
    tn = int(cm.sum() - tp - fn - fp)
    return {
        "n": len(y), "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=list(range(4)), average="macro", zero_division=0)),
        "high_support": tp + fn, "high_tp": tp, "high_fn": fn, "high_fp": fp, "high_tn": tn,
        "high_recall": tp / (tp + fn) if tp + fn else None,
        "high_fnr": fn / (tp + fn) if tp + fn else None,
        "high_fpr": fp / (fp + tn) if fp + tn else None,
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(y, pred, labels=list(range(4)),
            target_names=LABELS, output_dict=True, zero_division=0),
    }


def select_threshold(probs, y, max_fpr=0.25):
    """Illustrative project trade-off; not a clinical operating point."""
    rows = []
    for t in sorted(set(np.linspace(0, 1, 101).tolist() + [0.1])):
        p = predict(probs, t)
        high = y == HIGH
        rec = float((p[high] == HIGH).mean())
        fpr = float((p[~high] == HIGH).mean())
        rows.append({"threshold": float(t), "high_recall": rec, "high_fnr": 1-rec,
                     "high_fpr": fpr, "macro_f1": float(f1_score(y,p,labels=list(range(4)),average="macro",zero_division=0))})
    feasible = [r for r in rows if r["high_fpr"] <= max_fpr]
    if feasible:
        best = max(feasible, key=lambda r:(r["high_recall"],r["macro_f1"],-r["high_fpr"],r["threshold"]))
    else:
        best = min(rows, key=lambda r:(r["high_fpr"],-r["high_recall"],-r["macro_f1"]))
    return {**best, "max_fpr_constraint": max_fpr, "constraint_met": bool(feasible)}, rows


def save_confusion_matrix(path, metric):
    if not metric.get("n"):
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array(metric["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(7, 5.6))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(4), LABELS, rotation=25, ha="right")
    ax.set_yticks(range(4), LABELS)
    ax.set(xlabel="Predicted label", ylabel="Dataset label", title="Held-out test confusion matrix")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                    color="white" if cm[i,j] > cm.max()/2 else "black")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_error_summary(folder, df, probs, pred, token_lengths=None):
    """Record metadata for academic error analysis, never raw text/evidence/URLs."""
    y = targets(df)
    mask = (y == HIGH) & (pred != HIGH)
    rows = pd.DataFrame({
        "record_sha256": df.id.map(digest),
        "dataset_label": df.risk_label,
        "predicted_label": [LABELS[p] for p in pred],
        "high_probability": probs[:, HIGH],
        "is_original_candidate": original_mask(df),
        "word_count": df.post.astype(str).str.split().str.len(),
        "evidence_annotation_present": evidence_present(df.risk_evidence_spans),
    })
    if token_lengths is not None:
        rows["input_over_256_tokens"] = np.asarray(token_lengths) > 256
    # Only hashed IDs/metadata; no content exported.
    rows.loc[mask].to_csv(folder / "false_negative_metadata.csv", index=False)
    subset = rows.loc[mask]
    by_prediction = {str(k):int(v) for k,v in subset.predicted_label.value_counts().items()}
    summary = {"false_negatives": int(mask.sum()),
        "by_predicted_class": by_prediction,
        "original_candidate_false_negatives": int(subset.is_original_candidate.sum()),
        "with_evidence_annotations": int(subset.evidence_annotation_present.sum()),
        "over_256_tokens": int(subset.input_over_256_tokens.sum()) if token_lengths is not None else None,
        "note": "Annotation presence is metadata only; no sensitive spans or posts are exported. Expert qualitative adjudication remains outstanding."}
    write_json(folder / "error_analysis.json", summary)
    return summary
