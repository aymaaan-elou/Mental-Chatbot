"""Audit the supplied CSV splits without printing sensitive text."""
from itertools import combinations
from .common import RESULTS, LABELS, read_splits, original_mask, digest, evidence_present, write_json

def main():
    splits = read_splits()
    out = {"splits": {}, "overlap": {}}
    for name, df in splits.items():
        words = df.post.str.split().str.len()
        original = original_mask(df)
        out["splits"][name] = {
            "rows": len(df), "unique_sources": int(df.source_url.nunique()),
            "duplicate_ids": int(df.id.duplicated().sum()),
            "duplicate_post_rows": int(df.post.duplicated().sum()),
            "posts_with_conflicting_labels": int(df.groupby("post").risk_label.nunique().gt(1).sum()),
            "missing_values": {k:int(v) for k,v in df.isna().sum().items()},
            "risk_counts": {k:int(v) for k,v in df.risk_label.value_counts().reindex(LABELS, fill_value=0).items()},
            "original_candidates": int(original.sum()),
            "original_candidate_risk_counts": {k:int(v) for k,v in df.loc[original,"risk_label"].value_counts().reindex(LABELS,fill_value=0).items()},
            "word_length": {"mean":float(words.mean()), "median":float(words.median()), "max":int(words.max())},
            "evidence_annotation_present": int(evidence_present(df.risk_evidence_spans).sum())
        }
    for a,b in combinations(splits,2):
        x,y=splits[a],splits[b]
        out["overlap"][f"{a}_{b}"]={
            "source_url":len(set(x.source_url)&set(y.source_url)),
            "id":len(set(x.id)&set(y.id)),
            "exact_stripped_post":len(set(x.post.str.strip())&set(y.post.str.strip()))}
    write_json(RESULTS/"data_audit.json",out)
    if any(v for pair in out["overlap"].values() for v in pair.values()):
        raise RuntimeError("Split overlap detected; inspect aggregate data audit before training.")
    test=splits["test"]
    gold=test.loc[original_mask(test),["id","risk_label"]].copy()
    gold.insert(0,"record_sha256",gold.id.map(digest))
    gold.drop(columns="id").to_csv(RESULTS/"gold_proxy_manifest.csv",index=False)
    print("Audit passed. Gold proxy:",len(gold),"rows,",int((gold.risk_label=="high_risk").sum()),"High-risk labels.")
    print("Outputs:", RESULTS)

if __name__=="__main__":
    main()
