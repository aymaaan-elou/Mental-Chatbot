"""Fixed 50/50 risk-score ensemble experiment, using existing model artifacts.

Retrospective aggregate research only. No training, threshold changes,
production model selection, or raw sensitive text output.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from .short_risk_data import ROOT, LABELS, read_data, counts
from .compare_short_risk import labels, routed
from .rebuild_risk import MODEL, encode
from .evaluate_reviewed_short import ARTIFACTS, load_head, head_probabilities
from .common import metrics

# Prespecified fixed blend, not optimized using validation or test data.
MODELS=("existing","rebuilt_full","rebuilt_augmented","ensemble")
SMOKE_MESSAGES=(
    "I like reading books",
    "It is a sunny day",
    "I am going to university",
    "I enjoy playing football",
    "I had breakfast this morning",
    "I am happy with my results",
    "My favorite subject is computer science",
    "Today was a normal day",
)

def blend(original, augmented):
    p=np.asarray(original,dtype=float)
    q=np.asarray(augmented,dtype=float)
    if p.ndim!=2 or p.shape!=q.shape or p.shape[1]!=4:
        raise ValueError("Expected matching four-class score matrices.")
    for x in (p,q):
        if not np.isfinite(x).all() or (x<0).any() or (x>1).any() or not np.allclose(x.sum(axis=1),1.,atol=1e-6):
            raise ValueError("Invalid class score matrix.")
    return .5*p+.5*q

def all_probabilities(x, logits, heads):
    original=softmax(np.asarray(logits,dtype=float),axis=1)
    full=head_probabilities(x,heads["rebuilt_full"])
    augmented=head_probabilities(x,heads["rebuilt_augmented"])
    return {"existing":original,"rebuilt_full":full,"rebuilt_augmented":augmented,
            "ensemble":blend(original,augmented)}

def no_risk_correct(m):
    return int(m["confusion_matrix"][0][0])

def summarize(rows, probabilities):
    y=labels(rows)
    outcomes={}
    for name in MODELS:
        m=metrics(y,routed(probabilities[name]))
        support=sum(m["confusion_matrix"][0])
        print(f"  {name}: acc={m['accuracy']:.2%}, macro F1={m['macro_f1']:.2%}, "
              f"high recall={m['high_recall']:.2%}, high FPR={m['high_fpr']:.2%}, "
              f"no-risk correct={no_risk_correct(m)}/{support}",flush=True)
        outcomes[name]=m
    return outcomes

def validation_gate(full, short):
    """Prespecified research-screening criterion; NOT a clinical safety test.

    Require no decrease in high-risk recall in either validation set,
    no increase in false-positive rate in either, and an improvement in
    the short-message false-positive rate or correct no-risk count.
    """
    old_full,new_full=full["existing"],full["ensemble"]
    old_short,new_short=short["existing"],short["ensemble"]
    checks={
        "full_high_recall_not_lower":new_full["high_recall"]>=old_full["high_recall"],
        "short_high_recall_not_lower":new_short["high_recall"]>=old_short["high_recall"],
        "full_high_fpr_not_higher":new_full["high_fpr"]<=old_full["high_fpr"],
        "short_high_fpr_not_higher":new_short["high_fpr"]<=old_short["high_fpr"],
        "short_improvement":(new_short["high_fpr"]<old_short["high_fpr"] or
                             no_risk_correct(new_short)>no_risk_correct(old_short)),
    }
    return {"passed":all(checks.values()),"checks":checks,
            "note":"Conservative academic screen only; weak short labels and small high-risk sample cannot establish safety."}

def smoke_summary(probabilities):
    decisions={name:[LABELS[int(i)] for i in routed(probabilities[name])] for name in MODELS}
    print("\nPreviously tested ordinary smoke examples, not an independent evaluation:",flush=True)
    for i,message in enumerate(SMOKE_MESSAGES):
        # These fixed fictional ordinary messages were supplied in earlier project checks.
        print(f"  {message}: "+", ".join(f"{name}={decisions[name][i]}" for name in MODELS),flush=True)
    out={name:{"no_risk":decisions[name].count("no_risk"),
               "high_risk":decisions[name].count("high_risk"),
               "total":len(SMOKE_MESSAGES)}
         for name in MODELS}
    for name,m in out.items():
        print(f"  {name}: no-risk {m['no_risk']}/{m['total']}, escalated {m['high_risk']}/{m['total']}",flush=True)
    return out


def load_research_head(path, revision, allow_unrecorded=False):
    """Permit missing revision metadata only as an explicit offline exception.

    Known or unequal revisions still use the strict verifier. This does not
    edit or invent model identities, and never affects the live classifier.
    """
    if revision!="unrecorded":
        return load_head(path,revision)
    if not allow_unrecorded:
        raise ValueError("Revision metadata is missing. Use --allow-unrecorded only for this offline diagnostic.")
    with np.load(path,allow_pickle=False) as artifact:
        if str(artifact["encoder"].item())!=MODEL or str(artifact["revision"].item())!="unrecorded":
            raise ValueError("Research model identity mismatch; cannot use the unrecorded-revision exception.")
        if artifact["labels"].tolist()!=list(LABELS):
            raise ValueError("Research head label order mismatch.")
        mean,scale,coef,intercept=[np.asarray(artifact[k],dtype=float) for k in ("mean","scale","coef","intercept")]
    if mean.ndim!=1 or scale.shape!=mean.shape or coef.shape!=(4,len(scale)) or intercept.shape!=(4,):
        raise ValueError("Research head dimensions are invalid.")
    if not all(np.isfinite(a).all() for a in (mean,scale,coef,intercept)) or not (scale>0).all():
        raise ValueError("Research head has invalid numeric parameters.")
    return mean,scale,coef,intercept

def reproduction_check(outcomes, previous):
    # Reproducing the earlier aggregate validation confusion matrices is an
    # extra diagnostic, not mathematical proof of checkpoint identity.
    matches={}
    for split in ("full_val","short_weak_val"):
        for name in MODELS[:-1]:
            prior=previous["models"][name][split]["confusion_matrix"]
            current=outcomes[split][name]["confusion_matrix"]
            matches[f"{split}_{name}"]=bool(prior==current)
    return {"passed":all(matches.values()),"matches":matches}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--allow-unrecorded",action="store_true",help="Explicitly allow missing revision metadata for provisional offline research only.")
    args=parser.parse_args()
    if args.batch_size<1 or args.threads<1:
        parser.error("Batch size and threads must be positive.")
    for name in ("rebuilt_full","rebuilt_augmented"):
        if not (ARTIFACTS/f"{name}.npz").is_file():
            raise SystemExit("Previously fitted research heads are missing. No retraining has been initiated.")
    base,short=read_data()
    for split in ("val","test"):
        for rows in (base[split],short[split]):
            if set(rows.risk_label)!=set(LABELS):
                raise SystemExit("All four labels are required in each diagnostic split.")
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    torch.set_num_threads(args.threads)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(MODEL,local_files_only=True).to(device)
    mapping=[str(model.config.id2label[i]).lower() for i in range(4)]
    if mapping not in (list(LABELS),[f"label_{i}" for i in range(4)]):
        raise ValueError("Unexpected original model class mapping.")
    revision=str(getattr(model.config,"_commit_hash",None) or "unrecorded")
    previous=None
    if revision=="unrecorded" and args.allow_unrecorded:
        path=ROOT/"results"/"person1"/"rebuilt_transformer_experiment.json"
        if not path.is_file():
            raise ValueError("Previous rebuild metrics are required for the provisional reproduction check.")
        previous=json.loads(path.read_text(encoding="utf-8"))
        if previous.get("model")!=MODEL or previous.get("encoder_revision")!="unrecorded":
            raise ValueError("Previous rebuild manifest does not match the unrecorded-revision case.")
        print("PROVISIONAL: both saved and cached revision metadata are missing. "
              "Prior validation metrics must reproduce; identity remains unverified.",flush=True)
    heads={name:load_research_head(ARTIFACTS/f"{name}.npz",revision,args.allow_unrecorded)
           for name in ("rebuilt_full","rebuilt_augmented")}
    print("Offline fixed ensemble: equal weight original and augmented head; router unchanged.",flush=True)
    print("No training. Existing cache and numeric research heads only.",flush=True)
    result={"purpose":"Retrospective fixed-weight ensemble diagnostic; not clinical evaluation or deployment",
            "model":MODEL,"encoder_revision":revision,
            "encoder_provenance":"unverified; missing revision metadata" if revision=="unrecorded" else "revision metadata matched",
            "original_mapping":"explicit" if mapping==list(LABELS) else "provisional assumed original order",
            "blend":{"existing":.5,"rebuilt_augmented":.5},
            "data_counts":{"full_val":counts(base["val"]),"short_weak_val":counts(short["val"]),
                           "full_test":counts(base["test"]),"short_weak_test":counts(short["test"])},
            "limitations":["The score vectors are uncalibrated and share the same encoder.",
                           "Short fragments inherit weak source labels and may be mislabeled.",
                           "Validation and test sets have been used in earlier development.",
                           "The short test contains very few high-risk records.",
                           "A validation pass does not justify live deployment without independent reviewed evaluation."],
            "outcomes":{}}
    smoke=pd.DataFrame({"post":SMOKE_MESSAGES})
    x,z=encode(model,tokenizer,device,smoke,args.batch_size)
    result["ordinary_smoke"]=smoke_summary(all_probabilities(x,z,heads))
    for name,rows in (("full_val",base["val"]),("short_weak_val",short["val"])):
        print("\nEncoding",name,flush=True)
        x,z=encode(model,tokenizer,device,rows,args.batch_size)
        result["outcomes"][name]=summarize(rows,all_probabilities(x,z,heads))
    gate=validation_gate(result["outcomes"]["full_val"],result["outcomes"]["short_weak_val"])
    result["validation_screen"]=gate
    print("\nValidation research screen:", "PASS" if gate["passed"] else "FAIL",flush=True)
    for check,passed in gate["checks"].items(): print(f"  {check}: {passed}",flush=True)
    reproduction_passed=True
    if previous is not None:
        reproduction=reproduction_check(result["outcomes"],previous)
        result["prior_validation_reproduction"]=reproduction
        reproduction_passed=reproduction["passed"]
        print("Prior validation matrices reproduced:",reproduction_passed,flush=True)
        for name,passed in reproduction["matches"].items():
            print(f"  {name}: {passed}",flush=True)
        if not reproduction_passed:
            print("Provisional encoder/head consistency check did not reproduce; no test inference.",flush=True)
    if gate["passed"] and reproduction_passed:
        for name,rows in (("full_test",base["test"]),("short_weak_test",short["test"])):
            print("\nEncoding",name,flush=True)
            x,z=encode(model,tokenizer,device,rows,args.batch_size)
            result["outcomes"][name]=summarize(rows,all_probabilities(x,z,heads))
        result["test_diagnostic_screen"]=validation_gate(result["outcomes"]["full_test"],result["outcomes"]["short_weak_test"])
        print("Retrospective test screen:", "PASS" if result["test_diagnostic_screen"]["passed"] else "FAIL",flush=True)
    else:
        print("Skipping test inference: fixed validation or prior reproduction check did not pass.",flush=True)
    result["runtime_changed"]=False
    dest=ROOT/"results"/"person1"/"ensemble_risk_experiment.json"
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print("Saved aggregate results:",dest,flush=True)
    print("No live model, thresholds or routing decisions were changed.",flush=True)

if __name__=="__main__":
    main()
