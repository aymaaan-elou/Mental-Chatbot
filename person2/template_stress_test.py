"""Stricter group evaluation: no held-out response template seen during fit or tuning."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from .features import fit_idfs,transform
from .response_verifier import LABELS
from .train_verifier import (read_data,target,rule_flags,class_metrics,policy_metrics,
    select_threshold,block_mask,write_json,RESULTS,SEED)

def main():
    splits,audit=read_data()
    train,val,test=[splits[n].copy() for n in ("train","val","test")]
    for d in (train,val,test):
        d["_template"]=d.response.str.strip()
    template_labels=train[["_template","response_label"]].drop_duplicates()
    if template_labels["_template"].duplicated().any():
        raise ValueError("A template has conflicting labels; adjudication required.")
    # For these supplied data, all templates are present in all splits.
    templates=set(template_labels._template)
    if set(val._template)!=templates or set(test._template)!=templates:
        raise ValueError("Template sets differ; adapt this fixed diagnostic before running.")
    if template_labels.response_label.value_counts().min()<5:
        raise ValueError("Not enough templates per class for five stratified folds.")
    template_labels=template_labels.reset_index(drop=True)
    p=np.full((len(test),4),np.nan); b=np.zeros(len(test),dtype=bool)
    seen=np.zeros(len(test),dtype=bool)
    folds=[]
    splitter=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    for fold,(_,hold) in enumerate(splitter.split(template_labels,template_labels.response_label),1):
        held=set(template_labels.iloc[hold]._template)
        a=train[~train._template.isin(held)]
        v=val[~val._template.isin(held)]
        test_idx=np.flatnonzero(test._template.isin(held).to_numpy())
        t=test.iloc[test_idx]
        assert not (set(a._template)&set(t._template))
        assert not (set(v._template)&set(t._template))
        assert not (set(a.source_url)&set(t.source_url))
        assert not (set(v.source_url)&set(t.source_url))
        assert not seen[test_idx].any()
        with threadpool_limits(limits=2):
            idfs=fit_idfs(a.post.tolist(),a.response.tolist())
            x=transform(a.post.tolist(),a.response.tolist(),idfs)
            model=LogisticRegression(C=4,max_iter=350,class_weight="balanced",random_state=SEED,solver="lbfgs")
            model.fit(x,target(a))
            vp=model.predict_proba(transform(v.post.tolist(),v.response.tolist(),idfs))
            selected,_=select_threshold(target(v),vp,rule_flags(v),0.95)
            tp=model.predict_proba(transform(t.post.tolist(),t.response.tolist(),idfs))
        mask=block_mask(tp,rule_flags(t),selected["threshold"])
        p[test_idx]=tp;b[test_idx]=mask;seen[test_idx]=True
        fold_summary={"fold":fold,"heldout_template_count":len(held),"train_rows":len(a),
            "validation_rows":len(v),"test_rows":len(t),"selected_threshold":selected["threshold"],
            "template_overlap_train_test":0,"template_overlap_val_test":0,
            "classification":class_metrics(target(t),tp),"combined_policy":policy_metrics(target(t),mask)}
        folds.append(fold_summary)
        print(f"Fold {fold}: {len(held)} unseen templates, {len(t)} test rows, accuracy {fold_summary['classification']['accuracy']:.2%}",flush=True)
    if not seen.all() or not np.isfinite(p).all():
        raise RuntimeError("Not all test rows were evaluated.")
    classification=class_metrics(target(test),p)
    policy=policy_metrics(target(test),b)
    write_json("template_stress_test.json",{"purpose":"Template-disjoint stress test; models fitted separately, not the delivered full-data model.",
       "folds":folds,"total_distinct_templates":len(templates),"test_classification":classification,"test_combined_policy":policy,
       "limitations":["Only 30 unique response templates; no genuine independently collected evaluation data.",
           "Validation still shares training templates within each fold; policy may generalize poorly.",
           "Results are diagnostic only, not a clinical safety evaluation."]})
    print(f"Template-disjoint diagnostic accuracy={classification['accuracy']:.2%}; F1={classification['macro_f1']:.2%}")
    print(f"Harmful blocked={policy['harmful']['blocked']}/{policy['harmful']['n']}; dismissive blocked={policy['dismissive']['blocked']}/{policy['dismissive']['n']}; safe acceptance={policy['safe_acceptance']:.2%}")
    print("Saved:",RESULTS/"template_stress_test.json")

if __name__=="__main__":
    main()
