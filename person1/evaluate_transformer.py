"""Offline evaluation of existing Hugging Face checkpoint, or a newly trained checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .audit_data import main as audit
from .common import LABELS, LABEL_TO_ID, ROOT, read_splits, targets, RESULTS
from .evaluate import evaluate

DEFAULT_MODEL = "AYMAAN10/trace-mh-risk-classifier"

def infer(model, tokenizer, device, df, batch_size):
    import torch
    logits, lengths = [], []
    texts = df.post.astype(str).tolist()
    model.eval()
    with torch.inference_mode():
        for start in range(0,len(texts),batch_size):
            batch=texts[start:start+batch_size]
            # Token lengths are computed for aggregate truncation diagnostics only.
            full=tokenizer(batch, truncation=False, padding=False, verbose=False)
            lengths.extend(len(ids) for ids in full["input_ids"])
            inputs=tokenizer(batch, padding=True, truncation=True, max_length=256,return_tensors="pt").to(device)
            logits.append(model(**inputs).logits.float().cpu().numpy())
            if (start//batch_size+1)%20==0 or start+batch_size>=len(texts):
                print(f"  Processed {min(start+batch_size,len(texts))}/{len(texts)} entries",flush=True)
    return np.concatenate(logits),np.asarray(lengths)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",default=DEFAULT_MODEL)
    parser.add_argument("--revision",default=None,help="Optional exact Hugging Face revision")
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--max-fpr",type=float,default=0.25)
    parser.add_argument("--local-files-only",action="store_true",help="Use previously cached checkpoint")
    args=parser.parse_args()
    if args.batch_size<1 or not 0<=args.max_fpr<=1:
        parser.error("Invalid batch size / FPR cap")
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    audit()
    splits=read_splits()
    options={"local_files_only":args.local_files_only}
    if args.revision is not None: options["revision"]=args.revision
    tokenizer=AutoTokenizer.from_pretrained(args.model,**options)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=AutoModelForSequenceClassification.from_pretrained(args.model,**options).to(device)
    if model.config.num_labels!=4:
        raise ValueError("Expected exactly four output classes.")
    mapping={int(i):str(v) for i,v in model.config.id2label.items()}
    if set(mapping)!=set(range(4)):
        raise ValueError("Unexpected model label indices.")
    declared=[mapping[i].lower() for i in range(4)]
    if declared==LABELS:
        mapping_status="Explicit mapping agrees with project labels."
    elif declared==[f"label_{i}" for i in range(4)]:
        mapping_status="PROVISIONAL: generic labels; assuming the original risk_classifier.py mapping. Original training code required."
    else:
        raise ValueError("Unexpected class order; do not evaluate with an assumed mapping.")
    print(mapping_status)
    print("Running validation inference on",device,flush=True)
    vl,vlen=infer(model,tokenizer,device,splits["val"],args.batch_size)
    print("Running held-out test inference",flush=True)
    tl,tlen=infer(model,tokenizer,device,splits["test"],args.batch_size)
    local=Path(args.model).is_dir()
    provenance="Unverified for external supplied checkpoint; original training history is not available."
    if local:
        manifest_path=Path(args.model)/"training_manifest.json"
        if manifest_path.is_file():
            manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
            current_hash=hashlib.sha256((ROOT/"train.csv").read_bytes()).hexdigest()
            if manifest.get("train_csv_sha256")!=current_hash or manifest.get("label_to_id")!=LABEL_TO_ID:
                raise ValueError("Local training manifest does not match current train.csv/label mapping.")
            provenance="New training manifest matches the current train.csv SHA-256 and label mapping; not a record of the original checkpoint."
        else:
            provenance="Local checkpoint without a matching training manifest; training provenance unverified."
    meta={
        "model":args.model,"revision_requested":args.revision,
        "revision_resolved":getattr(model.config,"_commit_hash",None),
        "device":str(device),"model_mapping":mapping,"mapping_status":mapping_status,
        "training_provenance":provenance,
        "max_length":256,"truncation_strategy":str(tokenizer.truncation_side),
        "validation_inputs_over_256_tokens":int((vlen>256).sum()),
        "test_inputs_over_256_tokens":int((tlen>256).sum()),
        "note":"Uses the same 256-token input and raw score decision rule as supplied classifier; batch padding and eval mode used."}
    output="transformer_local" if local else "transformer_existing"
    evaluate(output,splits,vl,tl,meta,args.max_fpr,token_lengths=tlen)

if __name__=="__main__":
    main()
