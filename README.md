# Machine Learning for Network Intrusion Detection: Performance, Accuracy and Limitations

Companion code for **Study 02** of the *Technical Research Series 2026–2027* (independent technical research, not peer-reviewed).

Benchmark of Logistic Regression, Random Forest, Gradient Boosting and Isolation Forest on the official UNSW-NB15 train/test partitions, with two controls: a one-rule baseline and a TTL-feature ablation.

## Headline results (official test set, mean of 3 seeds)

| Model | Precision | Recall | F1 | False-positive rate | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Gradient Boosting | 0.822 | 0.985 | 0.897 | 0.261 | 0.986 |
| Random Forest | 0.816 | 0.986 | 0.893 | 0.273 | 0.979 |
| Logistic Regression | 0.782 | 0.977 | 0.869 | 0.333 | 0.966 |
| Isolation Forest (normal traffic only) | 0.851 | 0.404 | 0.547 | 0.085 | 0.810 |
| One rule: `sttl > 61` | 0.702 | 0.999 | 0.825 | 0.518 | 0.740 |

98.7 % of the Random Forest's false positives are normal flows with a source TTL of 62 or 254, the values that attack traffic carries in the testbed.

## Reproduce

1. Download the official partitions `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` from the [UNSW-NB15 page](https://research.unsw.edu.au/projects/unsw-nb15-dataset) into `./unsw`.
2. Check the hashes against `results/environment.json`:
   - training: `bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa`
   - testing: `734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559`
3. Run:

```bash
pip install scikit-learn pandas numpy
python run_experiment.py --data ./unsw --out results          # ~15 min on 2 CPU cores
python analysis_false_positives.py --data ./unsw --out results
```

Tested with Python 3.13, scikit-learn 1.9.1, pandas 3.0.5, NumPy 2.5.3.

## Files

| File | Content |
| --- | --- |
| `run_experiment.py` | Training, evaluation, per-category rates, ablation, one-rule baseline |
| `analysis_false_positives.py` | False positives by TTL group, TTL proxy features |
| `results/metrics.csv` | One row per model and seed |
| `results/metrics_summary.csv` | Mean and standard deviation across seeds |
| `results/per_category.csv` | Share of each attack category flagged, per model |
| `results/ablation.csv` | Random Forest with and without TTL features |
| `results/stump.csv` | Best single-feature rule |
| `results/false_positives_by_ttl.csv` | False-positive rate by source TTL group |
| `results/ttl_proxy_features.csv` | Non-TTL features that identify the TTL group |
| `results/environment.json` | Library versions, dataset hashes, seeds |

## Dataset licence

UNSW-NB15 is provided by UNSW Canberra and is free for academic research. Cite Moustafa & Slay (2015) when using it. The dataset is not redistributed in this repository.
