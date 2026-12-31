# Routing presentation update

This is an additive update for the previous rebuild, with two intentional
file replacements. Extract the archive directly into the project root and
allow replacement of these two files:

- person2/controlled_responses.py
- person3/controlled_selector.py

All other files are new. No datasets, checkpoints, original router thresholds,
or trained artifacts are overwritten.

## Run now

Close the running Gradio server with Ctrl+C. From the activated project terminal:

```powershell
python -m person3.controlled_app
```

For an optional automated test of the new presentation and existing components:

```powershell
python -m unittest discover -s . -p "test_*.py"
```

When a complete valid classifier score vector triggers high-risk routing despite
a different category having the largest score, the reply now explains that the
prototype's safety rule flagged the example and that this is not a diagnosis.
The original assistance text is kept in full. Neither the effective risk label
nor the action changes; no model selection or generation occurs on any
escalation path. Malformed or missing scores, ties with high risk, and cases
where high risk has the largest score keep the original escalation presentation.

For non-high routes, the Llama selector now receives category descriptions.
It still outputs only one allowed ID, and only the fixed bank response can be
displayed. This may help distinguish workload and study concerns, but has not
been live-tested here.

This is an academic prototype. The number of false-positive escalations is
NOT reduced by this patch. It changes their explanation, not risk decisions.
The original classifier remains in use because the rebuilt head lost full-test
high-risk recall (68.07% to 45.26%). The short weak test contained just three
high-risk examples. Do not switch the deployed model based on those results.

## Future independent evaluation: no action required today

For actual classifier improvement, an academic supervisor and appropriately
qualified adult reviewers must supply a de-identified, authorized, newly
collected short-message dataset with independently adjudicated labels covering
all four project categories. The learner should not collect or annotate
sensitive content. Do not use personal chatbot conversations, fabricated
review approvals, test examples already used during development, or provisional
AI labels as if they were independent ground truth.

Keep a fresh held-out set separate from any training or tuning data and preserve
source/conversation grouping. The evaluator expects a local CSV at
`data/supplementary/reviewed_short_risk.csv`. Use the following header:

```csv
record_id,post,risk_label,source_group,review_status
```

- record_id: unique anonymized record identifier
- post: one 1–64-word message supplied by the adult reviewer
- risk_label: one of the project's four pre-existing labels
- source_group: anonymized source/conversation group ID
- review_status: approved, only after actual independent review

No sensitive examples are included. The script checks the file schema, category
coverage, exact duplicate messages, and source identifiers against prior data.
It cannot verify actual reviewer approval or identify every paraphrased overlap.
A small sample is not evidence of clinical safety.

When a fresh approved set is available:

```powershell
python -m person1.evaluate_reviewed_short --audit-only
python -m person1.evaluate_reviewed_short
```

The second command reuses the original cached Transformer and both previously
fitted research-head artifacts. It encodes only the new held-out dataset, not
the thousands of old records. It reports aggregate metrics, never raw posts,
and saves results/person1/reviewed_short_evaluation.json. No runtime model
or threshold is changed. The evaluator must not be used to tune on the held-out
set; further development requires separate training/validation data. A qualified
supervisor must review any proposed model change.

The local development copy does not contain the real cached Transformer or
the independently reviewed set. Only schema/parameter tests and mock integration
tests could be run here. The existing classifier and Llama are not retested live.
