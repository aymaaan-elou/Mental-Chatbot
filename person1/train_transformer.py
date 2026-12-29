"""Optional NEW, reproducible fine-tune; never presented as the original training script."""
import argparse
import random
from pathlib import Path
import numpy as np
from .audit_data import main as audit
from .common import MODELS, ROOT, LABELS, LABEL_TO_ID, SEED, read_splits, targets, write_json

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--base-model",default="distilbert-base-uncased")
    parser.add_argument("--revision",default=None)
    parser.add_argument("--epochs",type=int,default=2)
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--learning-rate",type=float,default=2e-5)
    args=parser.parse_args()
    if args.epochs<1 or args.batch_size<1 or args.learning_rate<=0:
        parser.error("Invalid training options.")
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import transformers
    audit()
    # Only train.csv is used for fitting. No validation/test labels pass to training.
    train=read_splits()["train"]
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    options={} if args.revision is None else {"revision":args.revision}
    tokenizer=AutoTokenizer.from_pretrained(args.base_model,**options)
    model=AutoModelForSequenceClassification.from_pretrained(
        args.base_model,num_labels=4,id2label=dict(enumerate(LABELS)),
        label2id=LABEL_TO_ID,**options).to(device)
    texts=train.post.astype(str).tolist()
    labels=targets(train)
    def collate(indices):
        indices=list(indices)
        encoded=tokenizer([texts[i] for i in indices],padding=True,truncation=True,max_length=256,
            return_tensors="pt")
        encoded["labels"]=torch.tensor(labels[indices],dtype=torch.long)
        return encoded
    generator=torch.Generator().manual_seed(SEED)
    batches=DataLoader(list(range(len(train))),batch_size=args.batch_size,shuffle=True,
        collate_fn=collate,num_workers=0,generator=generator)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate)
    history=[]
    print("Training a NEW checkpoint on",device,flush=True)
    for epoch in range(args.epochs):
        model.train(); total=0.0; seen=0
        for step,batch in enumerate(batches,1):
            batch=batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss=model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step()
            n=batch["labels"].shape[0]; total+=float(loss.detach().cpu())*n; seen+=n
            if step%50==0:
                print(f"Epoch {epoch+1}/{args.epochs}, batch {step}/{len(batches)}, mean loss {total/seen:.4f}",flush=True)
        history.append({"epoch":epoch+1,"mean_training_loss":total/seen})
    output=MODELS/"transformer_new"
    output.mkdir(parents=True,exist_ok=True)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    import hashlib
    write_json(output/"training_manifest.json",{
        "description":"New training run, not the historical teammate checkpoint",
        "base_model":args.base_model,"requested_revision":args.revision,
        "resolved_revision":getattr(model.config,"_commit_hash",None),
        "train_csv_sha256":hashlib.sha256((ROOT/"train.csv").read_bytes()).hexdigest(),
        "train_rows":len(train),"label_to_id":LABEL_TO_ID,"max_length":256,
        "seed":SEED,"epochs":args.epochs,"batch_size":args.batch_size,
        "learning_rate":args.learning_rate,"torch_version":torch.__version__,
        "transformers_version":transformers.__version__,"history":history})
    print("New checkpoint saved:",output)

if __name__=="__main__":
    main()
