"""Fast offline TF-IDF comparison on original posts and weak short fragments."""
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from .common import metrics
from .short_risk_data import LABELS, ROOT, read_data, summary
from person2.router import decide_route

def labels(d):
    return np.array([LABELS.index(x) for x in d.risk_label], dtype=int)

def routed(p):
    # The original high-risk score handling AND router are unchanged.
    result=[]
    for row in p:
        pred=3 if row[3] > .10 else int(np.argmax(row))
        r=decide_route({"risk_level":LABELS[pred],"raw_probabilities":dict(zip(LABELS,map(float,row)))})
        result.append(LABELS.index(r["effective_level"]))
    return np.array(result,dtype=int)

def main():
    base, short=read_data()
    result={"data":summary(base,short),"models":{}}
    print(json.dumps(result["data"],indent=2),flush=True)
    for name, a in [("original",base["train"]),("augmented",pd.concat([base["train"],short["train"]],ignore_index=True))]:
        vectorizer=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=75000,sublinear_tf=True)
        x=vectorizer.fit_transform(a.post)
        weights=np.ones(len(a))
        if name=="augmented": weights[len(base["train"]):]=.5
        with threadpool_limits(limits=2):
            model=LogisticRegression(max_iter=350,C=4,class_weight="balanced",random_state=42)
            model.fit(x,labels(a),sample_weight=weights)
            result["models"][name]={}
            for label,d in [("full_val",base["val"]),("short_val",short["val"]),("full_test",base["test"]),("short_test",short["test"])]:
                p=model.predict_proba(vectorizer.transform(d.post))
                m=metrics(labels(d),routed(p))
                result["models"][name][label]=m
                print(f"{name} {label}: accuracy={m['accuracy']:.2%}, high recall={m['high_recall']:.2%}, high FPR={m['high_fpr']:.2%}, no-risk routed correctly={m['confusion_matrix'][0][0]}/{sum(m['confusion_matrix'][0])}",flush=True)
    dest=ROOT/"results"/"person1"/"short_risk_baseline.json"
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print("Saved aggregate metrics; no runtime changes.")
if __name__=="__main__":
    main()
