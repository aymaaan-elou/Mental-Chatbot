"""CPU-friendly offline Transformer-head rebuild, using the already cached encoder.

No production model, router threshold, or existing artifact is overwritten.
All outputs are aggregate; candidate parameters are not installed in the chatbot.
"""
import argparse
import json
import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .short_risk_data import ROOT, LABELS, read_data, summary
from .compare_short_risk import labels, routed
from .common import metrics

MODEL = "AYMAAN10/trace-mh-risk-classifier"

def encode(model, tokenizer, device, rows, batch_size):
    import torch
    vectors, original = [], []
    model.eval()
    with torch.inference_mode():
        for start in range(0,len(rows),batch_size):
            text=rows.post.iloc[start:start+batch_size].tolist()
            inputs=tokenizer(text,padding=True,truncation=True,max_length=256,
                             return_tensors="pt").to(device)
            out=model(**inputs,output_hidden_states=True,return_dict=True)
            h=out.hidden_states[-1].float()
            mask=inputs["attention_mask"].unsqueeze(-1).float()
            mean=(h*mask).sum(dim=1)/mask.sum(dim=1).clamp_min(1)
            vec=torch.cat([h[:,0,:],mean],dim=1)
            vectors.append(vec.cpu().numpy())
            original.append(out.logits.float().cpu().numpy())
            if start//batch_size%40==0 or start+batch_size>=len(rows):
                print(f"  Encoded {min(start+batch_size,len(rows))}/{len(rows)}",flush=True)
    return np.concatenate(vectors),np.concatenate(original)

def fit(x,y,weights):
    scale=StandardScaler()
    z=scale.fit_transform(x)
    with threadpool_limits(limits=2):
        classifier=LogisticRegression(C=.1,max_iter=350,class_weight="balanced",random_state=42)
        classifier.fit(z,y,sample_weight=weights)
    if classifier.classes_.tolist()!=list(range(4)):
        raise ValueError("All four training classes are required")
    return scale, classifier

def report(name,d,p):
    m=metrics(labels(d),routed(p))
    cm=m["confusion_matrix"]
    print(f"{name}: accuracy={m['accuracy']:.2%}, high recall={m['high_recall']:.2%}, high FPR={m['high_fpr']:.2%}, no-risk correct={cm[0][0]}/{sum(cm[0])}",flush=True)
    return m

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--audit-only",action="store_true")
    parser.add_argument("--allow-download",action="store_true",help="Only if the original Model is not cached")
    args=parser.parse_args()
    if args.batch_size<1 or args.threads<1: parser.error("Batch size and threads must be positive.")
    base,short=read_data()
    data_summary=summary(base,short)
    print(json.dumps(data_summary,indent=2),flush=True)
    if args.audit_only: return
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=not args.allow_download)
    model=AutoModelForSequenceClassification.from_pretrained(MODEL,local_files_only=not args.allow_download).to(device)
    mapping=[str(model.config.id2label[i]).lower() for i in range(4)]
    if mapping not in (list(LABELS),[f"label_{i}" for i in range(4)]):
        raise ValueError("Unexpected model class order")
    original_mapping="explicit" if mapping==list(LABELS) else "provisional assumed original order"
    print("Using frozen cached Transformer on",device,flush=True)
    X={}; L={}
    for s in ("train","val","test"):
        for kind,frames in (("full",base),("short_weak",short)):
            name=f"{kind}_{s}"
            print("Encoding",name,flush=True)
            X[name],L[name]=encode(model,tokenizer,device,frames[s],args.batch_size)
    revision=str(getattr(model.config,"_commit_hash",None) or "unrecorded")
    del model
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    result={"model":MODEL,"original_mapping":original_mapping,"encoder_revision":revision,"data":data_summary,
            "method":"Frozen Transformer embeddings with new explicit four-class logistic heads",
            "policy":"Existing classifier threshold and router unchanged; diagnostic only",
            "limitations":["The original fine-tune provenance is unverified.","Short excerpts inherit source-post labels; not independently adjudicated short messages.","Original test set has been examined repeatedly; not a fresh prospective test.","No live model changes, no clinical safety claim."],"models":{}}
    research_dir=ROOT/"models"/"person1"/"rebuild_research"
    research_dir.mkdir(parents=True,exist_ok=True)
    for name in ("existing","rebuilt_full","rebuilt_augmented"):
        result["models"][name]={}
        if name!="existing":
            x=X["full_train"]; y=labels(base["train"]); w=np.ones(len(y))
            if name=="rebuilt_augmented":
                x=np.vstack([x,X["short_weak_train"]])
                y=np.concatenate([y,labels(short["train"])])
                w=np.concatenate([w,np.full(len(short["train"]),.5)])
            scaler,head=fit(x,y,w)
            # Numeric research artifacts only; existing runtime never loads them.
            np.savez_compressed(research_dir/f"{name}.npz",mean=scaler.mean_,scale=scaler.scale_,
                                coef=head.coef_,intercept=head.intercept_,labels=np.asarray(LABELS),
                                encoder=np.asarray(MODEL),revision=np.asarray(revision))
        for split in ("val","test"):
            for kind,frames in (("full",base),("short_weak",short)):
                k=f"{kind}_{split}"
                p=softmax(L[k],axis=1) if name=="existing" else head.predict_proba(scaler.transform(X[k]))
                result["models"][name][k]=report(f"{name} {k}",frames[split],p)
    dest=ROOT/"results"/"person1"/"rebuilt_transformer_experiment.json"
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    print("Saved:",dest,"\nNo live model or routing policy was changed.",flush=True)

if __name__=="__main__":
    main()
