# Model training and Bayesian optimisation

This note describes the training and tuning workflow in this repository. Recorded statistics are imported development results; they are not a new training run. No reserved evaluator data are used for development.

## Data preparation contract

`pathsnap_real_training.py` owns the real-data preparation and candidate-feature pipeline. It reads the four whitespace-delimited files per trip, filters invalid GPS observations, stably sorts observations by timestamp, projects coordinates to a local UTM zone, selects five nearby directed road segments, and computes seven features per candidate. Candidate generation does not use route labels. Nearest-reference-segment labels are created afterward as provisional proxy targets.

The prepared cache is written locally under `data/processed/` and contains the `train.npz` and `student_test.npz` arrays. Feature order is defined by `FEATURES` in `pathsnap_real_training.py`; each observation has five candidates and seven features. The expected development split contains 80 training trips and 10 student-testing trips with disjoint IDs. Raw data and caches are excluded from Git.

## Reproduction

Install the declared requirements in an isolated Python environment. With only the permitted development partitions in place, run from the repository root:

```sh
python pathsnap_real_training.py prepare
python pathsnap_real_training.py train
python pathsnap_real_tune.py
python pathsnap_real_hmm.py
python -m pytest tests/test_training_contract.py -q
```

The trainer compares scaled logistic regression, Gaussian naive Bayes, decision tree, random forest, and histogram gradient boosting. It uses five grouped folds so observations from one trip do not appear in both the training and validation folds. Model selection uses mean training-fold macro F1; student-test metrics are reported after fitting. The tuned model and configuration are committed under `artifacts/official_tuning/` for inference; deployment does not need a training run.

The TPE search uses 15 trials, five startup trials, and seed 42. It optimises `max_iter`, `learning_rate`, `max_leaf_nodes`, `min_samples_leaf`, and `l2_regularization` using training folds only. The original full trial history is not available, so do not claim it is included or reproduced. A fresh run writes its own trial history.

## Recorded results and limits

| Model | Mean CV macro F1 |
| --- | ---: |
| Logistic regression | 0.83113 |
| Gaussian naive Bayes | 0.80109 |
| Decision tree | 0.85362 |
| Random forest | 0.85634 |
| Histogram gradient boosting | 0.85901 |
| Tuned histogram gradient boosting | 0.86000 |

HGB was selected by the highest baseline mean CV macro F1, not by the best student-test score. These are development proxy metrics, not verified per-fix ground truth or reserved-evaluator scores. The small CV gain is descriptive, not a claim of statistical significance. Review the recorded CSVs and plots under `results/` and the configurations under `artifacts/`.

Tests use small synthetic inputs as software fixtures; they are not experimental metrics. The full data pipeline requires the organiser-provided development data. Never use the evaluator partition to choose models, search spaces, hyperparameters, or thresholds.
