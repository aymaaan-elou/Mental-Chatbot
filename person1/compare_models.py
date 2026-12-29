"""Create an aggregate comparison table from completed offline evaluation runs."""
import json
import pandas as pd
from .common import RESULTS

def main():
    rows=[]
    for name in ("baseline","transformer_existing","transformer_local"):
        path=RESULTS/name/"metrics.json"
        if not path.is_file():
            print("Not yet evaluated:",name)
            continue
        report=json.loads(path.read_text(encoding="utf-8"))
        for variant in ("argmax_uncalibrated","threshold_0_1_uncalibrated","tuned_calibrated"):
            m=report["test"][variant]
            rows.append({"model":name,"decision_rule":variant,**{k:m[k] for k in (
                "n","accuracy","macro_f1","high_support","high_recall","high_fnr","high_fpr")},
                "temperature":report["temperature"] if variant=="tuned_calibrated" else 1,
                "threshold":report["policy"]["threshold"] if variant=="tuned_calibrated" else (0.1 if variant=="threshold_0_1_uncalibrated" else None),
                "mapping_status":report["metadata"].get("mapping_status","Documented numeric mapping"),
                "provenance":report["metadata"].get("training_provenance",report["metadata"].get("training_split","Unverified"))})
    if not rows:
        raise FileNotFoundError("Run at least one model evaluation first.")
    table=pd.DataFrame(rows)
    table.to_csv(RESULTS/"model_comparison.csv",index=False)
    print(table[["model","decision_rule","accuracy","macro_f1","high_recall","high_fnr","high_fpr"]].to_string(index=False))
    lines=["# Person 1 — Offline model comparison","",
           "All values below are computed from the supplied held-out test split.",
           "The external checkpoint's training provenance and generic label mapping remain unverified unless documented independently.",
           "This is an academic evaluation, not a clinical safety assessment.","",
           "| Model | Decision rule | Accuracy | Macro F1 | High recall | High FNR | High FPR |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        formatted=[f"{row[k]:.2%}" if row[k] is not None else "N/A" for k in
                   ("accuracy","macro_f1","high_recall","high_fnr","high_fpr")]
        lines.append("| "+" | ".join([row["model"],row["decision_rule"],*formatted])+" |")
    lines.extend(["","The tuned policy is fitted only using validation data, with an illustrative FPR cap.",
                  "Treat results for the existing checkpoint as provisional.",
                  "The original-candidate test proxy contains only three High-risk samples."])
    (RESULTS/"model_comparison.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("Saved:",RESULTS/"model_comparison.csv")

if __name__=="__main__":
    main()
