# Confidence-Based Adaptive Model Routing for Efficient NLP Inference

This project investigates whether confidence-based routing can reduce intent classification latency while maintaining accuracy. A TF-IDF logistic regression model processes each request first. If its confidence falls below a configurable threshold, DistilBERT makes the final prediction.

## Project structure

```text
project/
├── README.md
├── TODO.md
├── dataset.py          # CLINC150 download, validation, and label mapping
├── models/
│   ├── __init__.py
│   ├── base.py         # Shared classifier contract and prediction type
│   ├── logistic.py     # TF-IDF and logistic regression
│   └── distilbert.py   # Fine-tuned DistilBERT
├── notebooks/
│   ├── logistic.ipynb   # TF-IDF and logistic regression training
│   └── distilbert.ipynb # DistilBERT fine-tuning
├── router.py          # Confidence-based routing
├── evaluate.py        # Benchmarks and CSV results
├── plots.py           # Experimental plots
├── data/              # Local dataset cache
├── artifacts/         # Local trained models and preprocessing assets
├── results/           # Experimental CSVs and plots
├── report/            # Final report
└── description/       # Original project proposal
```

## Environment and data

From the repository root, install the locked dependencies and run the dataset check.

```sh
uv sync --locked
uv run --locked python -m project.dataset
```

The first dataset command downloads `data_full.json` into `project/data/`. Later runs use the local cache. The loader uses the original in-domain splits and checks their sample counts and label sets. [CLINC150 source](https://github.com/clinc/oos-eval)

| Split | Samples | Classes |
| --- | ---: | ---: |
| `train` | 15,000 | 150 |
| `val` | 3,000 | 150 |
| `test` | 4,500 | 150 |

```python
from project.dataset import load_data, load_label_mapping

train = load_data("train")
label2id = load_label_mapping()
id2label = {class_id: label for label, class_id in label2id.items()}
```

Each DataFrame contains `sample_id`, `text`, and `label`. IDs combine the split and the zero-based row position in the original file, such as `train-00000`. Text and intent labels retain their original values. Class IDs run from 0 to 149 in alphabetical order of the training labels.

## Train the models

From the repository root, open the notebook for the model you want to train. Run all cells with the project Python kernel.

### Logistic regression

```sh
uv run --locked jupyter notebook project/notebooks/logistic.ipynb
```

The notebook fits TF-IDF and logistic regression on `train` and compares `C` values of 1, 10, and 100 on `val`. It saves the pipeline with the highest validation macro F1 to `project/artifacts/logistic/model.joblib`.

On CLINC150 validation, `C=100` achieved 90.93% accuracy and 90.90% macro F1.

### DistilBERT

```sh
uv run --locked jupyter notebook project/notebooks/distilbert.ipynb
```

The notebook trains for three epochs and saves the checkpoint with the highest macro F1 on `val` in `project/artifacts/distilbert/`.

## Model contract

```python
def predict(self, text: str) -> Prediction:
    ...
```

Both classifiers inherit from `IntentClassifier`. The `Prediction` dataclass provides `label` for the original intent and `confidence` for the score in `[0, 1]`. Logistic regression uses the maximum `predict_proba` value, while DistilBERT uses the maximum softmax probability.

After training, load each classifier once and reuse it for predictions.

```python
from project.models.logistic import LogisticRegressionClassifier

logistic = LogisticRegressionClassifier()
print(logistic.predict("Set an alarm for 7 AM"))
```

```python
from project.models.distilbert import DistilBertClassifier

classifier = DistilBertClassifier()
prediction = classifier.predict("Set an alarm for 7 AM")
print(prediction.label, prediction.confidence)
```

## Evaluation contract

Compare standalone logistic regression, standalone DistilBERT, and adaptive routing. Report accuracy, macro F1, mean latency and p95 latency in milliseconds, and DistilBERT utilization, defined as the fraction of samples with `model_used` equal to `distilbert`.

Save per-sample results as CSV files under `project/results/` with this header.

```csv
sample_id,true_label,predicted_label,confidence,model_used,latency_ms
```

Use `logistic` and `distilbert` as the values for `model_used`. The field identifies the model that made the final prediction. For standalone runs, `confidence` comes from that model. For adaptive runs, it always records the initial logistic regression confidence.

- Use the same hardware and execution environment for all latency measurements. Run the main benchmark on CPU with a batch size of one.
- Load the models and warm up each configuration before timing. Measure from raw input text to final prediction, including vectorization, tokenization, and routing wherever they occur.
- Choose routing thresholds on validation data and reserve the test split for final evaluation. Use random seed `42` wherever applicable.

## Parallel development

- Logistic regression and DistilBERT can be developed separately using the shared loader and model contract.
- Routing and evaluation can use stand-ins that implement the `IntentClassifier` contract. Plotting can use example CSV rows with the shared header.

Track handoffs in [TODO.md](TODO.md).
