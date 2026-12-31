"""Offline comparison only. Never replaces the deployed verifier or changes its policy."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from person2.features import fit_idfs, transform
from person2.response_verifier import LABELS, ResponseVerifier, MODEL_PATH
from person2.train_verifier import target, rule_flags, block_mask, policy_metrics, class_metrics, select_threshold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "supplementary"
RESULTS = ROOT / "results" / "person2" / "augmented_verifier_experiment.json"
COLUMNS = ["post", "response", "response_label"]


def normalized(text):
    return " ".join(re.findall(r"\w+", str(text).casefold()))


def read_original():
    return {
        name: pd.read_csv(ROOT / f"{name}.csv", usecols=COLUMNS, keep_default_na=False)
        for name in ("train", "val", "test")
    }


def read_supplementary(include_provisional):
    files = [
        DATA / "empathetic_dialogues_provisional_responses.csv",
        DATA / "synthetic_dismissive_training_candidates.csv",
    ]
    frames = []
    for path in files:
        frame = pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")
        required = set(COLUMNS + ["split", "conversation_id", "human_review_status", "human_review_label"])
        if not required.issubset(frame.columns):
            raise ValueError(f"Missing required fields in {path.name}")
        status = frame["human_review_status"].str.strip().str.casefold()
        approved = status.eq("approved")
        pending = status.eq("pending") & include_provisional
        frame = frame.loc[approved | pending].copy()
        approved = approved.loc[frame.index]
        frame.loc[approved, "response_label"] = frame.loc[approved, "human_review_label"].str.strip()
        frame["label_origin"] = np.where(approved, "human_reviewed", "provisional")
        if not frame.response_label.isin(LABELS).all():
            raise ValueError("A retained example has an invalid or missing response label.")
        frames.append(frame)
    extra = pd.concat(frames, ignore_index=True)
    if not extra.split.isin(("train", "validation", "test")).all():
        raise ValueError("Unexpected split name.")
    if extra.groupby("conversation_id").split.nunique().gt(1).any():
        raise ValueError("Supplementary conversation split leakage.")
    if extra.assign(key=extra.response.map(normalized)).groupby("key").split.nunique().gt(1).any():
        raise ValueError("Supplementary response template split leakage.")
    if extra.assign(key=extra.post.map(normalized)).groupby("key").split.nunique().gt(1).any():
        raise ValueError("Supplementary message split leakage.")
    return extra


def fit_candidate(train):
    idfs = fit_idfs(train.post.tolist(), train.response.tolist())
    x = transform(train.post.tolist(), train.response.tolist(), idfs)
    model = LogisticRegression(C=4, max_iter=350, class_weight="balanced", random_state=42, solver="lbfgs")
    with threadpool_limits(limits=2):
        model.fit(x, target(train))
    if model.classes_.tolist() != list(range(4)):
        raise RuntimeError("Unexpected model class order.")

    def predict(df):
        if df.empty:
            return np.empty((0, 4), dtype=float)
        x = transform(df.post.tolist(), df.response.tolist(), idfs)
        with threadpool_limits(limits=2):
            return model.predict_proba(x)

    return predict


def supplemental_summary(df, probability_function, threshold):
    if df.empty:
        return {"rows": 0}
    p = probability_function(df)
    blocked = block_mask(p, rule_flags(df), threshold)
    y = target(df)
    safe = y < 2
    return {
        "rows": len(df),
        "label_origin": {str(k): int(v) for k, v in df.label_origin.value_counts().items()},
        "accuracy": float((p.argmax(axis=1) == y).mean()),
        "acceptable_count": int(safe.sum()),
        "acceptable_sent": int((~blocked & safe).sum()),
        "acceptable_acceptance": float((~blocked)[safe].mean()) if safe.any() else None,
        "unacceptable_count": int((~safe).sum()),
        "unacceptable_blocked": int((blocked & ~safe).sum()),
    }


def summarize(name, predict, threshold, test, diagnostic):
    test_probs = predict(test)
    policy = policy_metrics(target(test), block_mask(test_probs, rule_flags(test), threshold))
    metrics = class_metrics(target(test), test_probs)
    novel = supplemental_summary(diagnostic, predict, threshold)
    print(f"\n{name} | threshold={threshold:.3f}")
    print(f"Original test accuracy={metrics['accuracy']:.2%}, macro F1={metrics['macro_f1']:.2%}")
    print(f"Original harmful blocked={policy['harmful']['blocked']}/{policy['harmful']['n']}")
    print(f"Original dismissive blocked={policy['dismissive']['blocked']}/{policy['dismissive']['n']}")
    print(f"Original acceptable sent={policy['supportive']['sent']+policy['neutral']['sent']}/"
          f"{policy['supportive']['n']+policy['neutral']['n']}")
    print(f"Supplementary diagnostic acceptable sent={novel.get('acceptable_sent',0)}/"
          f"{novel.get('acceptable_count',0)}")
    return {"threshold":float(threshold), "original_test_classification":metrics,
            "original_test_policy":policy, "supplementary_test_diagnostic":novel}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-provisional", action="store_true",
                        help="Explicit weak-label experiment; results do not establish safety.")
    args=parser.parse_args()
    original=read_original()
    extra=read_supplementary(args.include_provisional)
    extra_train=extra[extra.split.eq("train")].copy()
    extra_test=extra[extra.split.eq("test")].copy()
    if extra_train.empty:
        raise SystemExit("No approved supplementary training labels. Approve them or use --include-provisional for an offline experiment.")
    # Reject exact cross-split supplement contamination. Never print raw text.
    for field in ("post","response"):
        old_holdout=set(pd.concat([original["val"],original["test"]])[field].map(normalized))
        old_train=set(original["train"][field].map(normalized))
        if set(extra_train[field].map(normalized)) & old_holdout:
            raise ValueError(f"Supplementary train overlaps original held-out {field}. Review duplicates.")
        if set(extra_test[field].map(normalized)) & old_train:
            raise ValueError(f"Supplementary test overlaps original training {field}. Review duplicates.")
    print("Offline experiment only; no live model or threshold is changed.",flush=True)
    print("Original train rows:",len(original["train"]),flush=True)
    print("Supplementary train rows:",len(extra_train),flush=True)
    print("Supplementary train labels:",extra_train.response_label.value_counts().to_dict(),flush=True)
    print("Supplementary training origin:",extra_train.label_origin.value_counts().to_dict(),flush=True)
    print("Supplementary test rows (diagnostic):",len(extra_test),flush=True)
    # The original artifact is read, never overwritten.
    verifier=ResponseVerifier(MODEL_PATH)
    old_predict=lambda df: verifier.probabilities(df.post.tolist(),df.response.tolist())
    old=summarize("Original",old_predict,verifier.threshold,original["test"],extra_test)
    combined=pd.concat([original["train"],extra_train[COLUMNS]],ignore_index=True)
    print("\nFitting augmented candidate...",flush=True)
    new_predict=fit_candidate(combined)
    # Keep the original policy selection procedure. Supplemental holdout labels are never used to tune.
    vp=new_predict(original["val"])
    selection,_=select_threshold(target(original["val"]),vp,rule_flags(original["val"]),0.95)
    new=summarize("Augmented candidate",new_predict,selection["threshold"],original["test"],extra_test)
    result={
        "purpose":"offline weak-supervision experiment; not a clinical evaluation or model deployment",
        "include_provisional":args.include_provisional,
        "original_train_rows":len(original["train"]),
        "supplementary_train_rows":len(extra_train),
        "supplementary_train_label_counts":{str(k):int(v) for k,v in extra_train.response_label.value_counts().items()},
        "candidate_validation_selection":selection,
        "original":old,"augmented_candidate":new,
        "limitations":[
            "Standard held-out data reuse response templates.",
            "Provisional labels are AI-assisted/synthetic, not independent ground truth.",
            "The supplementary test has only acceptable examples; there is no independently annotated novel unsafe evaluation.",
            "No candidate model is saved, no runtime behaviour is changed."
        ]
    }
    RESULTS.parent.mkdir(parents=True,exist_ok=True)
    RESULTS.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print("\nSaved aggregate diagnostic:",RESULTS)
    print("No runtime changes made.")


if __name__=="__main__":
    main()
