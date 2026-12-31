# Mental-Chatbot: additive rebuild

Extract this archive directly into the existing repository root, alongside the
original `person1`, `person2`, and `person3` directories. All Python filenames
are new. No original modules, models, thresholds, datasets, or reports are replaced.

## 1. Transformer experiment

In the existing activated Python environment:

```powershell
python -m person1.rebuild_risk
```

This uses the already downloaded Hugging Face checkpoint as a frozen feature
extractor. It compares the existing classifier, a new head fitted on original
training posts, and a new head fitted on original posts plus weak short
fragments. It performs inference rather than retraining all Transformer
parameters. The code trains both heads with explicit label order. The original
model's generic label mapping remains provisional. The optional supplementary
DailyDialog CSV is used if present in `data/supplementary/`.

All excerpts are derived in memory from existing data, using explicitly
annotated spans as anchors where available. They inherit source-post labels
and may not represent the standalone message's actual risk. Exact duplicate
fragments and conflicting labels are removed, no raw examples are printed or
exported, and source groups remain disjoint. The extremely sparse high-risk short
holdout does NOT establish reliable high-risk handling.

The command saves aggregate metrics to
`results/person1/rebuilt_transformer_experiment.json`.
Numeric-only head artifacts are in `models/person1/rebuild_research/`, for
research only. The current app will not load them. Do not replace the deployed
model on the basis of this weak-label experiment. Independent expert-reviewed
short-message evaluation across every class is still needed.

The original Transformer is not cached in the development environment used to
prepare this patch; the command must be executed on the Windows computer.
If the checkpoint has been removed from the local cache, `--allow-download`
allows retrieving the same model. Default batch size is 8. Use
`--batch-size 4` if memory is limited.

## 2. Local bounded-response app

```powershell
python -m unittest person2.test_controlled_responses -v
python -m person3.controlled_app
```

Open the printed local URL. The new app uses the real original classifier,
unchanged risk router and genuine local Ollama model. Llama selects an allowed
response ID; the user sees fixed candidate wording, not free-form output.
Invalid responses and model failures use the existing fallback. High-risk
decisions bypass selection entirely and use the existing escalation. This new
app corrects the free-form verifier's unnecessary rejection of bank text by
using a strict exact-membership gate for this bounded output space; it does not
weaken checks for free-form generation. The previous app and verifier remain
available unchanged.

This is a local academic prototype for invented classroom examples only. The
fixed responses are candidate wording, not expert-reviewed clinical advice.
The original classifier can still falsely escalate ordinary messages, and the
new app does not pretend to fix that. The new head experiment must be evaluated
before any possible future integration. Eleven controlled-response unit tests
were run using mocked model calls; no live Ollama or Gradio run was possible
here. Real model and UI testing must take place locally.

## 3. Reproduce the fast aggregate baseline experiment (optional)

```powershell
python -m person1.compare_short_risk
```

The included JSON from this experiment contains aggregate metrics, not raw data.
Full posts and weak fragments are assessed separately with the unchanged
router. The full test set has already been examined during project development,
so these are retrospective comparisons, not a new prospective clinical study.

For a quick live check before opening the graphical interface, run
`python -m person3.controlled_check`. It uses five previously tested fictional
ordinary messages. Results are smoke-test observations, not independent evaluation.
