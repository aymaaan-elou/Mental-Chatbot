"""In-memory academic data augmentation. Never prints/posts/exports original text.

Short fragments inherit source labels and are NOT standalone expert annotations.
Only train fragments fit models. Validation and test fragments are diagnostic.
"""
import ast
import hashlib
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("no_risk", "mild_risk", "moderate_risk", "high_risk")
SPLITS = ("train", "val", "test")

def norm(text):
    return " ".join(str(text).casefold().split())

def key(text):
    return hashlib.sha256(norm(text).encode("utf-8")).hexdigest()

def candidate_fragments(post, label, annotations):
    # Retain context from the supplied post rather than stripping an annotated
    # phrase out of its surroundings. Never synthesize sensitive examples.
    words=post.split()
    clean=" ".join(words)
    if label == "no_risk":
        return [" ".join(words[:48])] if len(words)>=4 else []
    try:
        parts=ast.literal_eval(str(annotations))
    except (ValueError,SyntaxError):
        return []
    if not isinstance(parts,list):
        return []
    for part in parts:
        if not isinstance(part,str) or not part.strip():
            continue
        match=re.search(re.escape(" ".join(part.split())),clean,re.IGNORECASE)
        if match is None:
            continue
        first=len(clean[:match.start()].split())
        if match.start() and clean[match.start()-1] != " ":
            first=max(0,first-1)
        last=len(clean[:match.end()].split())
        if last-first>64:
            continue
        width=max(48,last-first)
        start=max(0,first-(width-(last-first))//2)
        start=min(start,max(0,len(words)-width))
        end=min(len(words),start+width)
        if end<last:
            end=last
            start=max(0,end-width)
        snippet=" ".join(words[start:end])
        if 4<=len(snippet.split())<=64 and norm(part) in norm(snippet):
            return [snippet]
    return []

def read_data(root=ROOT):
    base = {}
    extra = {}
    for split in SPLITS:
        path = root / f"{split}.csv"
        df = pd.read_csv(path, keep_default_na=False)
        required = {"post", "id", "source_url", "risk_label", "risk_evidence_spans"}
        if not required.issubset(df):
            raise ValueError(f"Missing required columns in {split}.csv")
        if not set(df.risk_label).issubset(LABELS):
            raise ValueError("Unknown risk label")
        if df.id.duplicated().any() or df.source_url.str.strip().eq("").any():
            raise ValueError("Duplicate record ID or missing source")
        base[split] = df[["post", "risk_label", "source_url", "id"]].copy()
        rows = []
        for row in df.itertuples(index=False):
            for frag in candidate_fragments(row.post, row.risk_label, row.risk_evidence_spans):
                rows.append({"post":frag,"risk_label":row.risk_label,
                             "source_url":row.source_url,"origin":"weak_source_excerpt"})
        extra[split] = pd.DataFrame(rows, columns=["post","risk_label","source_url","origin"])
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i+1:]:
            if set(base[a].source_url) & set(base[b].source_url):
                raise ValueError("Original source split overlap")
    daily_path = root / "data" / "supplementary" / "daily_dialog_provisional_no_risk.csv"
    if daily_path.exists():
        daily = pd.read_csv(daily_path, keep_default_na=False, encoding="utf-8-sig")
        if daily.groupby("conversation_id").split.nunique().gt(1).any():
            raise ValueError("Supplementary conversation split overlap")
        for name, split in [("train","train"),("validation","val"),("test","test")]:
            selected = daily[daily.split.eq(name)].copy()
            # Respect an explicit rejection. Pending labels remain weak, not reviewed.
            status=selected.human_review_status.str.lower().str.strip()
            selected=selected[status.eq("pending") | (status.eq("approved") & selected.human_review_label.eq("no_risk"))]
            selected=selected[selected.risk_label.eq("no_risk") & selected.post.str.strip().ne("")]
            more=pd.DataFrame({"post":selected.post,"risk_label":"no_risk",
                               "source_url":"daily:"+selected.conversation_id.astype(str),
                               "origin":"weak_daily_dialog"})
            extra[split]=pd.concat([extra[split],more],ignore_index=True)
    # Exclude all exact cross-split fragment duplicates and any fragment identical
    # to a full item in another split; remove conflicting labels within each split.
    base_keys={s:set(base[s].post.map(key)) for s in SPLITS}
    extra_keys={s:set(extra[s].post.map(key)) for s in SPLITS}
    for s in SPLITS:
        others = set().union(*(base_keys[t] | extra_keys[t] for t in SPLITS if t != s))
        d=extra[s].assign(_key=extra[s].post.map(key))
        conflicts=d.groupby("_key").risk_label.nunique()
        d=d[~d._key.isin(others | set(conflicts[conflicts>1].index) | base_keys[s])]
        extra[s]=d.drop_duplicates("_key").drop(columns="_key").reset_index(drop=True)
    return base, extra

def counts(df):
    return {label:int(df.risk_label.eq(label).sum()) for label in LABELS}

def summary(base, extra):
    return {"full":{s:counts(base[s]) for s in SPLITS},
            "short_weak":{s:counts(extra[s]) for s in SPLITS},
            "short_origins":{s:{str(k):int(v) for k,v in extra[s].origin.value_counts().items()} for s in SPLITS},
            "note":"Source-disjoint, exact cross-split fragment duplicates removed; fragment labels are weak proxies; not clinical validation."}
