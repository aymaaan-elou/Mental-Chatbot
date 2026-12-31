# Final offline ensemble experiment

Extract the archive into the project root (merge the person1 folder).
It contains only new files. Keep the current chatbot and all existing models.

Run:

```powershell
python -m person1.compare_ensemble
```

Requires the previous rebuild and routing-update modules and the numeric
research heads saved by person1.rebuild_risk. Reuses the already cached
Transformer. No training, no downloads, no changes to production routing.

The candidate is a fixed equal-weight average of the original scores and the
augmented rebuilt head scores. The two heads share the frozen encoder.
The experiment compares original, rebuilt-full, rebuilt-augmented and ensemble
under the unchanged classifier threshold and router, with no search over
weights or thresholds.

It first reports results for the eight previously used fictional ordinary
messages, then evaluates full validation (1,020 records) and the existing
weak short validation (345 records for the previously observed dataset).
If a fixed conservative validation screen fails, it saves the results and
stops without spending time on test inference. If it passes, it evaluates
the original full test and weak short test, reporting every result.

The screen requires that high-risk recall and false-positive rates are not
worse than the existing model on either validation split and that the short
validation results improve in false positives or correct no-risk routes.
It is an academic screening rule, not a clinically justified operating point.
Neither a screen pass nor better results on the already-used test set establishes
fitness for real use: short-fragment labels are weak, the test contains very
few high-risk examples, and a fresh independently reviewed set is still needed.
No model is overwritten or installed even if the candidate passes the screen.

Only aggregate data and the explicitly listed ordinary fictional smoke
messages are printed. Raw original posts and evidence spans are not exported.

Output: results/person1/ensemble_risk_experiment.json

Optional numerical tests:

```powershell
python -m person1.test_compare_ensemble -v
```

The numerical tests can run without Torch or downloaded weights.
