# Engine Predictive Maintenance

Machine-learning classification project using six engine sensor measurements and the `Engine Condition` target.

## Repository structure

```text
.
├── data/engine_data.csv
├── src/
│   ├── validate_data.py
│   ├── prepare_data.py
│   └── train.py
├── artifacts/
│   ├── best_model.joblib
│   ├── model_comparison.csv
│   ├── experiment_log.csv
│   ├── evaluation_metrics.json
│   └── model_metadata.json
├── app.py
├── requirements.txt
└── .github/workflows/pipeline.yml
```

## Run locally

```bash
pip install -r requirements.txt
python -m src.validate_data
python -m src.prepare_data
python -m src.train
streamlit run app.py
```

## GitHub Actions

The workflow has two jobs. **prepare-data** validates the dataset, creates the stratified 80/20 split and uploads `train.csv`/`test.csv` as the workflow artifact `train-test-splits`. **train-and-publish** downloads that artifact, tunes the models, writes every explored parameter combination to `artifacts/experiment_log.csv`, and commits the model outputs. It runs on pushes to `main` and via **Actions → Predictive Maintenance ML Pipeline → Run workflow**. It validates the dataset, prepares a stratified 80/20 split, tunes three candidate models using 5-fold stratified cross-validation on the training partition, evaluates the selected model on the held-out test partition, and commits generated model artifacts.

In GitHub, enable **Settings → Actions → General → Workflow permissions → Read and write permissions**. The workflow also declares `contents: write`; repository/organization policy may still restrict it.

The workflow commits only the model outputs in `artifacts/`, not the temporary train/test CSVs.

## Streamlit Community Cloud

Deploy this repository by selecting `app.py` as the main file. Ensure the latest successful pipeline run has committed `artifacts/best_model.joblib` and its metadata before deployment.

## Important interpretation and limitations

- The target is `Engine Condition` with values 0 and 1. Confirm the business meaning of each class with the dataset owner before interpreting a prediction as “maintenance required”.
- The dataset has no timestamp or engine identifier. This project therefore predicts the supplied condition label; it does not estimate remaining useful life or time-to-failure.
- A random stratified split is used because chronological/group identifiers are not available.
- The test set is held out from hyperparameter selection. F1 for class 1 is the selection metric; inspect precision, recall, confusion matrix and ROC-AUC before operational use.
- This is a project prototype, not a safety-critical maintenance decision system.
