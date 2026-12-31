"""Evaluate existing saved research heads on a supervisor-provided fresh test set.

Offline aggregate research only. Does not train, tune, promote a model, change
routing, expose raw messages, or establish fitness for real mental-health use.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from .short_risk_data import ROOT, LABELS, read_data, counts, key
from .compare_short_risk import labels, routed
from .rebuild_risk import MODEL, encode
from .common import metrics

FIELDS=("record_id","post","risk_label","source_group","review_status")
ARTIFACTS=ROOT/"models"/"person1"/"rebuild_research"
DEFAULT_DATA=ROOT/"data"/"supplementary"/"reviewed_short_risk.csv"

def read_reviewed(path):
    rows=pd.read_csv(path,dtype=str,keep_default_na=False,encoding="utf-8-sig")
    if not set(FIELDS).issubset(rows.columns):
        raise ValueError("Dataset is missing required columns; see the schema.")
    rows=rows[list(FIELDS)].copy()
    if rows.empty or rows.apply(lambda col:col.str.strip().eq("").any()).any():
        raise ValueError("Dataset has no records or contains blank required fields.")
    if not rows.review_status.str.strip().str.lower().eq("approved").all():
        raise ValueError("All records must be approved by an independent qualified adult reviewer.")
    if set(rows.risk_label)!=set(LABELS):
        raise ValueError("The held-out set must represent all four project labels.")
    if rows.record_id.duplicated().any() or rows.post.map(key).duplicated().any():
        raise ValueError("Duplicate record IDs or normalized messages.")
    lengths=rows.post.str.split().str.len()
    if not lengths.between(1,64).all():
        raise ValueError("This diagnostic evaluates messages of 1–64 whitespace-separated words.")
    return rows

def verify_no_overlap(rows,known_post_keys,known_source_groups):
    if set(rows.post.map(key)) & known_post_keys:
        raise ValueError("The reviewed set overlaps a previously used message. Retain a fresh held-out set.")
    if set(rows.source_group) & known_source_groups:
        raise ValueError("Source-group overlap with previous data.")

def load_head(path, revision):
    with np.load(path,allow_pickle=False) as artifact:
        if str(artifact["encoder"].item())!=MODEL or str(artifact["revision"].item())!=revision or revision=="unrecorded":
            raise ValueError("Research head encoder revision cannot be verified.")
        if artifact["labels"].tolist()!=list(LABELS):
            raise ValueError("Research head label order mismatch.")
        scalemean,scale,coef,intercept=[np.asarray(artifact[k],dtype=float) for k in ("mean","scale","coef","intercept")]
    if scalemean.ndim!=1 or scale.shape!=scalemean.shape or coef.shape!=(4,len(scale)) or intercept.shape!=(4,):
        raise ValueError("Research head dimensions are invalid.")
    if not all(np.isfinite(a).all() for a in (scalemean,scale,coef,intercept)) or not (scale>0).all():
        raise ValueError("Research head has invalid numeric parameters.")
    return scalemean,scale,coef,intercept

def head_probabilities(x, head):
    mean, scale, coef, intercept=head
    if x.ndim!=2 or x.shape[1]!=len(mean) or not np.isfinite(x).all():
        raise ValueError("Invalid feature dimensions or values.")
    return softmax(((x-mean)/scale) @ coef.T+intercept,axis=1)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DEFAULT_DATA)
    parser.add_argument("--audit-only",action="store_true")
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--threads",type=int,default=4)
    args=parser.parse_args()
    if args.batch_size<1 or args.threads<1:
        parser.error("Batch size and threads must be positive.")
    if not args.data.is_file():
        raise SystemExit("No independently reviewed test set supplied. See ROUTING_UPDATE.md. Do not substitute AI-generated or provisional labels.")
    rows=read_reviewed(args.data)
    base,short=read_data()
    prior=[*base.values(),*short.values()]
    verify_no_overlap(rows,set().union(*(set(d.post.map(key)) for d in prior)),
                      set().union(*(set(d.source_url) for d in prior)))
    audit={"rows":len(rows),"label_counts":counts(rows),
           "source_groups_per_label":{k:int(rows.loc[rows.risk_label.eq(k),"source_group"].nunique()) for k in LABELS},
           "exact_matches_to_previous_data":0,
           "limitations":["Reviewer approval and source independence are supplied metadata, not independently verified by this script.",
                          "Exact duplicate checks do not detect paraphrased duplicates.",
                          "Short-message data alone cannot establish clinical reliability."]}
    print(json.dumps(audit,indent=2),flush=True)
    if args.audit_only: return
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    torch.set_num_threads(args.threads)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(MODEL,local_files_only=True).to(device)
    mapping=[str(model.config.id2label[i]).lower() for i in range(4)]
    if mapping not in (list(LABELS),[f"label_{i}" for i in range(4)]):
        raise ValueError("Unexpected original model class mapping.")
    revision=str(getattr(model.config,"_commit_hash",None) or "unrecorded")
    heads={name:load_head(ARTIFACTS/f"{name}.npz",revision) for name in ("rebuilt_full","rebuilt_augmented")}
    x,original=encode(model,tokenizer,device,rows,args.batch_size)
    all_probs={"existing":softmax(original,axis=1),**{name:head_probabilities(x,h) for name,h in heads.items()}}
    outcomes={}
    for name,probs in all_probs.items():
        m=metrics(labels(rows),routed(probs))
        outcomes[name]=m
        print(f"{name}: accuracy={m['accuracy']:.2%}, macro-F1={m['macro_f1']:.2%}, high recall={m['high_recall']:.2%}, high FPR={m['high_fpr']:.2%}",flush=True)
    result={"audit":audit,"encoder":MODEL,"encoder_revision":revision,
            "original_mapping":"explicit" if mapping==list(LABELS) else "provisional",
            "models":outcomes,"note":"No test tuning, no production changes. Do not select or deploy clinical models based on this result alone."}
    dest=ROOT/"results"/"person1"/"reviewed_short_evaluation.json"
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    print("Saved aggregate evaluation; no changes to live classifier or routing.")

if __name__=="__main__":
    main()
