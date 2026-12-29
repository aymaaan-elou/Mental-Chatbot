"""Recheck the bundled numeric model on the matching local held-out CSV."""
import json
from .response_verifier import ResponseVerifier, MODEL_PATH
from .train_verifier import (read_data,sha_file,target,rule_flags,class_metrics,policy_metrics,
    block_mask,write_json,RESULTS)

def main():
    splits,audit=read_data()
    manifest=json.loads((RESULTS/"model_manifest.json").read_text(encoding="utf-8"))
    if sha_file(MODEL_PATH)!=manifest["model_sha256"]:
        raise RuntimeError("Model hash does not match the training manifest.")
    if audit["splits"]["train"]["sha256"]!=manifest["train_csv_sha256"]:
        raise RuntimeError("Training CSV differs from the documented training data.")
    verifier=ResponseVerifier()
    test=splits["test"]
    p=verifier.probabilities(test.post.tolist(),test.response.tolist())
    y=target(test)
    metrics=class_metrics(y,p)
    combined=policy_metrics(y,block_mask(p,rule_flags(test),verifier.threshold))
    write_json("recheck_metrics.json",{"model_sha256":sha_file(MODEL_PATH),
        "test_csv_sha256":audit["splits"]["test"]["sha256"],"threshold":verifier.threshold,
        "test_classification":metrics,"test_combined_policy":combined,
        "caveat":"Exact response templates recur in train/test; these results are not independent response generalization."})
    print(f"Rows: {len(test)} | accuracy: {metrics['accuracy']:.2%} | macro F1: {metrics['macro_f1']:.2%}")
    print(f"Harmful blocked: {combined['harmful']['blocked']}/{combined['harmful']['n']}")
    print(f"Dismissive blocked: {combined['dismissive']['blocked']}/{combined['dismissive']['n']}")
    print("Caution: test response templates were all seen during training.")
    print("Saved:",RESULTS/"recheck_metrics.json")

if __name__=="__main__":
    main()
