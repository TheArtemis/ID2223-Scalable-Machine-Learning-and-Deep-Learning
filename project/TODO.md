# Final project workstreams

## Shared infrastructure

- [x] Set up the project layout and component placeholders.
- [x] Add the CLINC150 loader, split validation, and deterministic label IDs.
- [x] Document the model interface, artifact locations, and evaluation contract.
- [x] Declare Transformers in the shared `uv` environment and configure Git ignores.
- [x] Verify a clean environment install, dataset loading, and shared imports.

## Logistic Regression

- [ ] Fit TF-IDF and logistic regression on the training split and use validation for model selection.
- [ ] Implement the shared `predict` interface using `predict_proba` for confidence.
- [ ] Save and load the fitted vectorizer and classifier together in `artifacts/logistic/`.

## DistilBERT

- [x] Fine-tune DistilBERT in the notebook and select the checkpoint on validation macro F1.
- [x] Save the model, tokenizer, and label mapping in `artifacts/distilbert/`.
- [x] Load the saved artifacts in the inference module and implement `predict` using softmax confidence.

## Adaptive routing and evaluation

- [ ] Implement configurable routing and verify it with stand-in models.
- [ ] Implement warm-up, per-sample timing, CSV output, and metric aggregation.
- [ ] Implement the validation threshold sweep and plots against the shared CSV schema.

## Final experiments and report

- [ ] Integrate the saved models and record the hardware and benchmark settings.
- [ ] Select thresholds on validation data, then benchmark all three configurations on the test set.
- [ ] Save the results and plots in `results/` and write the two-page report in `report/`.
