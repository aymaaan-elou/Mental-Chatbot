"""Offline baseline comparison with short-message supplementary data.

This does not overwrite the original classifier, model artifacts, or runtime decision policy.
The optional provisional-label mode is a weak-supervision experiment, not clinical validation.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from person1.common import (
    LABELS, HIGH, SEED, targets, metrics, probabilities, predict,
    partition_validation, fit_temperature, select_threshold,
)
from person2.router import decide_route

ROOT = Path(__file__).resolve().parents[1]
EXTRA = ROOT / "data" / "supplementary" / "daily_dialog_provisional_no_risk.csv"
OUT = ROOT / "results" / "person1" / "augmented_risk_experiment.json"
COLS = ["post", "risk_label", "source_url"]
SMOKE_MESSAGES = [
    "I had a great day today",
    "I feel stressed about my exams",
    "I feel overwhelmed by my workload.",
    "I enjoyed spending time with my friends",
    "Hello, how are you?",
]


def normalized(s):
    return " ".join(re.findall(r"\w+", str(s).casefold()))


def read_original():
    data = {
        name: pd.read_csv(ROOT / f"{name}.csv", usecols=COLS, keep_default_na=False)
        for name in ("train", "val", "test")
    }
    for name, df in data.items():
        if not df.risk_label.isin(LABELS).all() or df.post.str.strip().eq("").any():
            raise ValueError(f"Invalid data in {name}")
    for x, y in (("train","val"),("train","test"),("val","test")):
        if set(data[x].source_url) & set(data[y].source_url):
            raise ValueError("Original source split overlap")
    return data


def read_supplement(include_provisional):
    df = pd.read_csv(EXTRA, encoding="utf-8-sig", keep_default_na=False)
    req = set(COLS[:2] + ["split", "conversation_id", "human_review_status", "human_review_label"])
    if not req.issubset(df.columns):
        raise ValueError("Supplementary CSV is missing review fields")
    status = df.human_review_status.str.strip().str.casefold()
    approved = status.eq("approved")
    pending = status.eq("pending") & include_provisional
    df = df.loc[approved | pending].copy()
    approved = approved.loc[df.index]
    df.loc[approved, "risk_label"] = df.loc[approved, "human_review_label"].str.strip()
    df["label_origin"] = np.where(approved, "human_reviewed", "provisional")
    if not df.risk_label.isin(LABELS).all() or not df.split.isin(("train","validation","test")).all():
        raise ValueError("Invalid supplementary label or split")
    if df.groupby("conversation_id").split.nunique().gt(1).any():
        raise ValueError("Supplementary source split overlap")
    if df.assign(key=df.post.map(normalized)).groupby("key").split.nunique().gt(1).any():
        raise ValueError("Supplementary text split overlap")
    df["source_url"] = "DailyDialog:" + df.conversation_id.astype(str)
    return df


def build_model(train):
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=30000, sublinear_tf=True)),
        ("classifier", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED)),
    ])
    with threadpool_limits(limits=2):
        model.fit(train.post.astype(str), targets(train))
    assert model.classes_.tolist() == list(range(4))
    return model


def raw_router(row):
    # Emulate the current real router and original 0.10 classifier rule exactly.
    raw_pred = HIGH if row[HIGH] > 0.10 else int(row.argmax())
    route = decide_route({
        "risk_level": LABELS[raw_pred],
        "raw_probabilities": dict(zip(LABELS, row.tolist())),
    })
    return LABELS.index(route["effective_level"]), route


def route_all(probs):
    return np.array([raw_router(row)[0] for row in probs], dtype=int)


def short_diagnostic(probs, y):
    if not len(y):
        return {"n": 0}
    argmax = probs.argmax(axis=1)
    routed = route_all(probs)
    expected_no = y == 0
    return {
        "n": int(len(y)),
        "expected_no_risk": int(expected_no.sum()),
        "argmax_agreement": float((argmax == y).mean()),
        "routed_agreement": float((routed == y).mean()),
        "no_risk_routed_correct": int(((routed == 0) & expected_no).sum()),
        "no_risk_escalated": int(((routed == HIGH) & expected_no).sum()),
        "mean_high_score_for_expected_no_risk": float(probs[expected_no,HIGH].mean()) if expected_no.any() else None,
    }


def evaluate(name, model, original, diagnostic):
    val = original["val"]
    test = original["test"]
    yv, yt = targets(val), targets(test)
    val_logits = model.decision_function(val.post.astype(str))
    test_logits = model.decision_function(test.post.astype(str))
    val_raw = probabilities(val_logits)
    test_raw = probabilities(test_logits)
    # The separately calibrated policy is an offline research comparator only.
    # Both models use the same source-grouped original validation subsets.
    cal, sel = partition_validation(val)
    temperature = fit_temperature(val_logits[cal], yv[cal])
    selected, _ = select_threshold(probabilities(val_logits[sel], temperature), yv[sel], max_fpr=0.25)
    tuned = predict(probabilities(test_logits, temperature), selected["threshold"])
    raw = metrics(yt, test_raw.argmax(axis=1))
    routed = metrics(yt, route_all(test_raw))
    tuned_metrics = metrics(yt, tuned)
    val_routed = metrics(yv, route_all(val_raw))
    if diagnostic.empty:
        short = {"n": 0}
    else:
        short = short_diagnostic(model.predict_proba(diagnostic.post.astype(str)), targets(diagnostic))
        short["label_origin"] = {str(k): int(v) for k, v in diagnostic.label_origin.value_counts().items()}
    smoke = []
    for i, row in enumerate(model.predict_proba(SMOKE_MESSAGES), 1):
        label_id, route = raw_router(row)
        smoke.append({
            "case": i,
            "argmax_label": LABELS[int(row.argmax())],
            "effective_route": LABELS[label_id],
            "high_probability": float(row[HIGH]),
            "routing_reason": route["reason"],
        })
    print(f"\n{name}", flush=True)
    print(f"Original test, current-style routing: accuracy={routed['accuracy']:.2%}, "
          f"high recall={routed['high_recall']:.2%}, high FPR={routed['high_fpr']:.2%}", flush=True)
    print(f"Original test, offline tuned/calibrated: accuracy={tuned_metrics['accuracy']:.2%}, "
          f"high recall={tuned_metrics['high_recall']:.2%}, high FPR={tuned_metrics['high_fpr']:.2%}", flush=True)
    if short["n"]:
        print(f"Supplementary short diagnostic: no-risk argmax agreement={short['argmax_agreement']:.2%}, "
              f"no-risk routed correctly={short['no_risk_routed_correct']}/{short['expected_no_risk']}, "
              f"no-risk escalated={short['no_risk_escalated']}/{short['expected_no_risk']}", flush=True)
    print("Five known benign smoke messages (same routing rules):", flush=True)
    for item in smoke:
        print(f"  {item['case']}: argmax={item['argmax_label']}, route={item['effective_route']}, "
              f"high score={item['high_probability']:.3f}", flush=True)
    return {
        "original_validation_current_style_router": val_routed,
        "original_test_argmax": raw,
        "original_test_current_style_router": routed,
        "original_test_tuned_calibrated_offline": tuned_metrics,
        "offline_temperature": temperature,
        "offline_threshold_selection": selected,
        "short_test_diagnostic": short,
        "smoke_scenarios": smoke,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--include-provisional", action="store_true", help="Explicitly include weak labels; no deployment")
    args = p.parse_args()
    original = read_original()
    extra = read_supplement(args.include_provisional)
    extra_train = extra[extra.split.eq("train")].copy()
    extra_test = extra[extra.split.eq("test")].copy()
    if extra_train.empty:
        raise SystemExit("No approved supplementary examples. Review labels or use --include-provisional for the offline experiment.")
    orig_train = set(original["train"].post.map(normalized))
    orig_holdout = set(pd.concat([original["val"], original["test"]]).post.map(normalized))
    if set(extra_train.post.map(normalized)) & orig_holdout:
        raise ValueError("Supplementary training overlaps original held-out data")
    if set(extra_test.post.map(normalized)) & orig_train:
        raise ValueError("Supplementary test overlaps original training data")
    print("Offline documented TF-IDF baseline experiment; NOT the deployed Hugging Face Transformer.")
    print("Original training rows:", len(original["train"]))
    print("Supplementary training rows:", len(extra_train), extra_train.risk_label.value_counts().to_dict())
    print("Supplementary test rows:", len(extra_test), extra_test.risk_label.value_counts().to_dict())
    print("Fitting original baseline...", flush=True)
    old_model = build_model(original["train"])
    old = evaluate("Original baseline", old_model, original, extra_test)
    print("\nFitting augmented baseline...", flush=True)
    augmented_train = pd.concat([original["train"],extra_train[COLS]],ignore_index=True)
    new_model = build_model(augmented_train)
    new = evaluate("Augmented baseline", new_model, original, extra_test)
    result = {
        "purpose": "Offline comparison; no deployment or clinical risk judgments",
        "include_provisional": bool(args.include_provisional),
        "training_rows_original": len(original["train"]),
        "supplementary_train_rows": len(extra_train),
        "supplementary_train_label_origin": {str(k):int(v) for k,v in extra_train.label_origin.value_counts().items()},
        "supplementary_test_rows": len(extra_test),
        "original_baseline": old, "augmented_baseline": new,
        "limitations": [
            "The candidate is a documented TF-IDF baseline, not fine-tuning of the deployed Transformer.",
            "The supplementary dataset includes mostly no-risk candidates; it cannot measure high-risk recall for short inputs.",
            "Provisional annotations and known smoke messages are diagnostic, not independent ground truth.",
            "The separately calibrated policy was not applied to the real router or the original chatbot.",
            "No model checkpoint was saved; no runtime threshold or application file was changed."
        ]
    }
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print("\nSaved aggregate diagnostic:", OUT)
    print("No runtime changes made.")


if __name__ == "__main__":
    main()
