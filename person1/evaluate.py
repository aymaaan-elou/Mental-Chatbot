"""Shared offline evaluation pipeline; policy selection never reads the held-out test labels."""
import pandas as pd
from .common import (LABELS, RESULTS, targets, original_mask, partition_validation, fit_temperature,
    probabilities, predict, calibration_metrics, metrics, select_threshold, write_json,
    save_confusion_matrix, save_error_summary)

def evaluate(name, splits, val_logits, test_logits, metadata, max_fpr=0.25, token_lengths=None):
    folder = RESULTS / name
    folder.mkdir(parents=True, exist_ok=True)
    val, test = splits["val"], splits["test"]
    vy, ty = targets(val), targets(test)
    cal, select = partition_validation(val)
    temperature = fit_temperature(val_logits[cal], vy[cal])
    vraw = probabilities(val_logits[select])
    vcal = probabilities(val_logits[select], temperature)
    policy, curve = select_threshold(vcal, vy[select], max_fpr=max_fpr)
    pd.DataFrame(curve).to_csv(folder/"validation_threshold_curve.csv", index=False)
    traw = probabilities(test_logits)
    tcal = probabilities(test_logits, temperature)
    raw_pred = predict(traw)
    existing_pred = predict(traw, 0.1)
    tuned_pred = predict(tcal, policy["threshold"])
    gold = original_mask(test)
    report = {"metadata":metadata, "label_order":LABELS,
        "temperature":temperature, "policy":policy,
        "validation": {"calibration_rows":len(cal),"policy_selection_rows":len(select),
            "calibration_source_count":int(val.iloc[cal].source_url.nunique()),
            "policy_selection_source_count":int(val.iloc[select].source_url.nunique()),
            "source_overlap":0,
            "uncalibrated":calibration_metrics(vraw,vy[select]),
            "calibrated":calibration_metrics(vcal,vy[select])},
        "test": {"argmax_uncalibrated":metrics(ty,raw_pred),
            "threshold_0_1_uncalibrated":metrics(ty,existing_pred),
            "tuned_calibrated":metrics(ty,tuned_pred),
            "uncalibrated_probabilities":calibration_metrics(traw,ty),
            "calibrated_probabilities":calibration_metrics(tcal,ty)},
        "gold_proxy": {"definition":"Held-out test IDs without 'aug'; not independently adjudicated.",
            "argmax_uncalibrated":metrics(ty[gold],raw_pred[gold]),
            "threshold_0_1_uncalibrated":metrics(ty[gold],existing_pred[gold]),
            "tuned_calibrated":metrics(ty[gold],tuned_pred[gold])},
        "limitations":["Offline academic evaluation, not evidence of clinical validity.",
            "Threshold constraint is illustrative, not a clinically approved risk policy.",
            "Original-candidate proxy is small; independent expert review is missing."]}
    report["error_analysis"]=save_error_summary(folder,test,tcal,tuned_pred,token_lengths)
    save_confusion_matrix(folder/"confusion_matrix.png",report["test"]["tuned_calibrated"])
    write_json(folder/"metrics.json",report)
    selected=report["test"]["tuned_calibrated"]
    print(f"{name}: accuracy={selected['accuracy']:.4f}, macro F1={selected['macro_f1']:.4f}, "
          f"High recall={selected['high_recall']:.4f}, High FNR={selected['high_fnr']:.4f}")
    print("Results:",folder)
    return report
