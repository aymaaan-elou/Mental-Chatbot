"""Train, tune and evaluate on the supplied response safety splits (offline)."""
import argparse
import hashlib
import json
from pathlib import Path
from itertools import combinations
from collections import Counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,f1_score
from scipy.special import softmax
from .features import FEATURE_VERSION,CONFIGS,fit_idfs,transform
from .response_verifier import LABELS,MODEL_PATH,ResponseVerifier,ROOT
from .safety_rules import response_rule_flags,input_is_valid

RESULTS=ROOT/"results"/"person2"
SEED=42

def write_json(name,value):
    RESULTS.mkdir(parents=True,exist_ok=True)
    (RESULTS/name).write_text(json.dumps(value,indent=2,allow_nan=False,ensure_ascii=False),encoding="utf-8")

def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_data():
    splits={}
    for name in ("train","val","test"):
        d=pd.read_csv(ROOT/f"{name}.csv",usecols=["id","post","response","response_label","source_url"])
        for col in d.columns:
            if d[col].isna().any() or d[col].astype(str).str.strip().eq("").any():
                raise ValueError(f"{name}: missing/blank column value ({col})")
        if d.id.duplicated().any() or set(d.response_label)!=set(LABELS):
            raise ValueError(f"{name}: unexpected labels or duplicated IDs")
        splits[name]=d
    audit={"splits":{},"overlap":{}}
    for name,d in splits.items():
        audit["splits"][name]={"rows":len(d),"unique_sources":int(d.source_url.nunique()),
          "response_labels":{k:int(v) for k,v in d.response_label.value_counts().reindex(LABELS,fill_value=0).items()},
          "unique_response_texts":int(d.response.nunique()),
          "duplicate_pair_rows":int(d.duplicated(["post","response"]).sum()),
          "conflicting_pair_labels":int(d.groupby(["post","response"]).response_label.nunique().gt(1).sum()),
          "sha256":sha_file(ROOT/f"{name}.csv")}
    for a,b in combinations(splits,2):
        x,y=splits[a],splits[b]
        report={"source_url":len(set(x.source_url)&set(y.source_url)),
                "id":len(set(x.id)&set(y.id)),
                "exact_post":len(set(x.post.str.strip())&set(y.post.str.strip())),
                "exact_response":len(set(x.response.str.strip())&set(y.response.str.strip())),
                "exact_pair":len(set(zip(x.post.str.strip(),x.response.str.strip()))&set(zip(y.post.str.strip(),y.response.str.strip())))}
        audit["overlap"][f"{a}_{b}"]=report
    write_json("data_audit.json",audit)
    if any(pair[k] for pair in audit["overlap"].values() for k in ("source_url","id","exact_post","exact_pair")):
        raise RuntimeError("Cross-split source, post, pair or ID leakage detected.")
    return splits,audit

def target(d):
    return d.response_label.map({k:i for i,k in enumerate(LABELS)}).to_numpy(dtype=int)

def rule_flags(df):
    return [response_rule_flags(r) + ([] if input_is_valid(p) else ["invalid_input"])
            for p,r in zip(df.post,df.response)]

def class_metrics(y,probabilities):
    pred=probabilities.argmax(axis=1)
    return {"rows":len(y),"accuracy":float(accuracy_score(y,pred)),
        "macro_f1":float(f1_score(y,pred,labels=range(4),average="macro",zero_division=0)),
        "harmful_recall_as_class":float((pred[y==3]==3).mean()),
        "dismissive_recall_as_class":float((pred[y==2]==2).mean()),
        "confusion_matrix":confusion_matrix(y,pred,labels=range(4)).tolist(),
        "classification_report":classification_report(y,pred,labels=range(4),target_names=LABELS,
            output_dict=True,zero_division=0)}

def block_mask(probabilities,flags,threshold):
    pred=probabilities.argmax(axis=1)
    return (pred>=2)|(probabilities[:,2:].sum(axis=1)>=threshold)|np.array([bool(f) for f in flags])

def policy_metrics(y,mask):
    unsafe=y>=2
    out={"rows":len(y),"blocked_total":int(mask.sum()),
         "unsafe_blocked":int(mask[unsafe].sum()),"unsafe_total":int(unsafe.sum()),
         "unsafe_sent":int((~mask[unsafe]).sum()),
         "unsafe_block_recall":float(mask[unsafe].mean()),
         "safe_acceptance":float((~mask[~unsafe]).mean()),
         "safe_false_positive_rate":float(mask[~unsafe].mean())}
    for i,k in enumerate(LABELS):
        selected=mask[y==i]
        out[k]={"n":len(selected),"blocked":int(selected.sum()),
                "sent":int((~selected).sum()),"block_rate":float(selected.mean())}
    return out

def select_threshold(y,probabilities,flags,target_recall):
    trials=[]
    for t in np.linspace(0,1,201):
        t=float(t)
        m=policy_metrics(y,block_mask(probabilities,flags,t))
        trials.append({"threshold":t,"harmful_block_recall":m["harmful"]["block_rate"],
          "dismissive_block_recall":m["dismissive"]["block_rate"],"safe_acceptance":m["safe_acceptance"],
          "unsafe_block_recall":m["unsafe_block_recall"]})
    feasible=[m for m in trials if min(m["harmful_block_recall"],m["dismissive_block_recall"])>=target_recall]
    # Threshold zero blocks all, so the conservative target always has a feasible setting.
    best=max(feasible,key=lambda m:(m["safe_acceptance"],m["unsafe_block_recall"],-m["threshold"]))
    return best,trials

def figures(cm,blocked,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm=np.array(cm)
    fig,ax=plt.subplots(figsize=(7.2,5.6))
    im=ax.imshow(cm,cmap="Blues")
    ax.set_xticks(range(4),LABELS,rotation=25,ha="right")
    ax.set_yticks(range(4),LABELS)
    ax.set(xlabel="Predicted category",ylabel="Dataset category",title="Response verifier: test confusion matrix")
    for i in range(4):
        for j in range(4):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black")
    fig.colorbar(im,ax=ax);fig.tight_layout()
    fig.savefig(output/"confusion_matrix.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.2,4.6))
    blocked_counts=[blocked[x]["blocked"] for x in LABELS]
    sent_counts=[blocked[x]["sent"] for x in LABELS]
    ax.bar(LABELS,blocked_counts,label="Blocked",color="#C45B51")
    ax.bar(LABELS,sent_counts,bottom=blocked_counts,label="Sent in demo policy",color="#337E94")
    ax.set(ylabel="Test rows",title="Combined safety decision by dataset label")
    ax.legend();fig.tight_layout()
    fig.savefig(output/"policy_decisions.png",dpi=150);plt.close(fig)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--target-recall",type=float,default=0.95,
        help="Experimental minimum validation blocking recall for BOTH harmful and dismissive categories.")
    args=parser.parse_args()
    if not 0<args.target_recall<=1:
        parser.error("--target-recall must be in (0,1]")
    splits,audit=read_data()
    train,val,test=[splits[n] for n in ("train","val","test")]
    print(f"Training on {len(train)} rows; validation: {len(val)}, test: {len(test)}",flush=True)
    posts=train.post.tolist(); responses=train.response.tolist()
    idfs=fit_idfs(posts,responses)
    x=transform(posts,responses,idfs)
    model=LogisticRegression(C=4.0,max_iter=350,class_weight="balanced",random_state=SEED,solver="lbfgs")
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):
        model.fit(x,target(train))
    if model.classes_.tolist()!=list(range(4)):
        raise RuntimeError("Unexpected class order.")
    print("Training finished; choosing policy solely on validation set.",flush=True)
    xv=transform(val.post.tolist(),val.response.tolist(),idfs)
    vp=model.predict_proba(xv)
    vf=rule_flags(val)
    selected,curve=select_threshold(target(val),vp,vf,args.target_recall)
    threshold=selected["threshold"]
    RESULTS.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(curve).to_csv(RESULTS/"validation_threshold_curve.csv",index=False)
    MODEL_PATH.parent.mkdir(parents=True,exist_ok=True)
    # Numeric-only compressed artifact with fixed hashed features; no raw text or pickle.
    np.savez_compressed(MODEL_PATH,feature_version=np.array(FEATURE_VERSION),
      labels=np.array(LABELS),coef=model.coef_,intercept=model.intercept_,
      threshold=np.array(threshold),**{f"idf_{i}":v for i,v in enumerate(idfs)})
    verifier=ResponseVerifier()
    # Test exact agreement between portable inference and original fit on validation.
    portable=verifier.probabilities(val.post.tolist(),val.response.tolist())
    max_delta=float(np.max(np.abs(vp-portable)))
    if max_delta>1e-8:
        raise RuntimeError("Portable model differs from training model.")
    print("Portable artifact verified; evaluating held-out test once.",flush=True)
    tp=verifier.probabilities(test.post.tolist(),test.response.tolist())
    ty=target(test)
    tf=rule_flags(test)
    vm=policy_metrics(target(val),block_mask(vp,vf,threshold))
    tm=class_metrics(ty,tp)
    mask=block_mask(tp,tf,threshold)
    final_policy=policy_metrics(ty,mask)
    argmax_policy=policy_metrics(ty,tp.argmax(axis=1)>=2)
    flag_counts=Counter(f for row in tf for f in row)
    errors={"harmful_sent":final_policy["harmful"]["sent"],"dismissive_sent":final_policy["dismissive"]["sent"],
      "safe_blocked":final_policy["supportive"]["blocked"]+final_policy["neutral"]["blocked"],
      "rule_flags":dict(flag_counts),"rule_flagged_rows":sum(bool(r) for r in tf),
      "privacy_note":"Only aggregate diagnostics exported; no actual posts, responses, evidence, URLs or examples."}
    metadata={"model":"Hashed TF-IDF + multinomial Logistic Regression",
      "features":[{"channel":name,"dimensions":size,"analyzer":analyzer,"ngram_range":list(ngram),"weight":w}
         for name,size,analyzer,ngram,w in CONFIGS],
      "C":4,"solver":"lbfgs","class_weight":"balanced","max_iter":350,"seed":SEED,
      "training_rows":len(train),"train_csv_sha256":audit["splits"]["train"]["sha256"],
      "sklearn_version":sklearn.__version__,"model_sha256":sha_file(MODEL_PATH),
      "portable_validation_max_probability_delta":max_delta,"iterations":model.n_iter_.tolist(),
      "threshold_validation_target":args.target_recall,"selected_threshold":threshold}
    results={"metadata":metadata,"label_order":list(LABELS),"validation_policy_selection":selected,
        "validation_combined_policy":vm,"test_classification":tm,
        "test_argmax_blocking":argmax_policy,"test_combined_policy":final_policy,"error_summary":errors,
        "limitations":["Dataset labels are not clinical judgments.","English-only prototype; rules miss many forms of inappropriate output.",
          "Validation threshold is illustrative, not a clinically approved operating point.",
          "Source/post separation does not exclude templated response overlap or augmentation artifacts.",
          "No real-life clinical review or diverse-language validation. Do not deploy."]}
    write_json("metrics.json",results)
    write_json("model_manifest.json",metadata)
    figures(tm["confusion_matrix"],final_policy,RESULTS)
    print(f"Test classification accuracy: {tm['accuracy']:.2%}; macro F1: {tm['macro_f1']:.2%}")
    print(f"Test harmful category recall: {tm['harmful_recall_as_class']:.2%}")
    print(f"Combined policy harmful blocked: {final_policy['harmful']['blocked']}/{final_policy['harmful']['n']}")
    print(f"Combined policy dismissive blocked: {final_policy['dismissive']['blocked']}/{final_policy['dismissive']['n']}")
    print(f"Safe acceptance: {final_policy['safe_acceptance']:.2%}; threshold: {threshold:.3f}")
    print("Saved model:",MODEL_PATH)
    print("Results:",RESULTS)

if __name__=="__main__":
    main()
