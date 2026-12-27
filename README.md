# Inverted Labels in a Public Malicious URL Dataset

Code and results for the paper "Inverted Labels in a Public Malicious URL Dataset: A Corrected
Benchmark and a Format-Robust Host-Path Network" by Ibrahim Saad Mohsin, Lara Mwafaq Al-Sammarai and Saif S. Kareem.

The last 96,005 rows of the Kaggle file are the PhishStorm data, with almost all of their labels inverted.
This was first reported by Lamichhane et al. (doi: 10.5281/zenodo.23184584).

## Data
Download `malicious_phish.csv` (not included) from
https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset

## Create the corrected file
    pip install -r requirements.txt
    python label_correction.py malicious_phish.csv malicious_phish_corrected.csv

This changes 95,913 of the 651,191 labels. The other scripts read the original file and correct it themselves.

## Repeat the audit
    python dataset_audit.py malicious_phish.csv

## Repeat the experiments
Seeds 42 to 46; settings `dedup` (random split), `stripped` (no prefix) and `domain` (unseen domains).

Original labels (features `word`, `char` or `char-mlp`):

    python repeated_experiments.py malicious_phish.csv dedup word 42 43 44 45 46

Corrected labels (one seed per run; features `word` or `char`):

    python corrected_experiments.py malicious_phish.csv dedup char 42

Models trained on the original labels and tested against both label sets:

    python corrected_experiments.py malicious_phish.csv dedup word 42 linear     # logistic regression
    python corrected_experiments.py malicious_phish.csv dedup char 42 original   # neural network

New URLs (first prepare the lists as described in `build_new_urls.py`):

    python build_new_urls.py malicious_phish.csv openphish_history.txt link_lists new_urls.csv
    python new_url_test.py malicious_phish.csv new_urls.csv char 42        # LogReg, naive Bayes (word: also LightGBM)
    python new_url_test.py malicious_phish.csv new_urls.csv char 42 mlp    # neural network
    python new_url_statistics.py malicious_phish.csv new_urls.csv         # domains, paths and final "/"

Character-level CNN and format-robust pipelines (`raw`, `bare`, `uniform`, `hosts` or `augment`; split `random` or `domain`):

    python format_experiments.py malicious_phish.csv new_urls.csv cnn random hosts 42
    python format_experiments.py malicious_phish.csv new_urls.csv cnn random raw 42 original   # original labels

Proposed model HP-CNN (`hp`) and simpler models (`cnn`, `logreg`); training data `kaggle` or `recent`:

    python proposed_model.py malicious_phish.csv new_urls.csv hp random hosts recent 42

Further models (`urlnet` = URLNet with its published layer sizes, `mlp`, `lstm`, `trans`, `hpu` = HP-CNN without weights) and the second phishing source:

    python build_second_source.py malicious_phish.csv new_urls.csv phishing-links-ACTIVE1.txt second_source.csv
    python model_comparison.py malicious_phish.csv new_urls.csv second_source.csv trans hosts recent 42
    python comparison_statistics.py new_urls.csv second_source.csv    # after all runs, in the same folder
    python threshold_check.py new_urls.csv second_source.csv          # 5% threshold set on separate benign domains

The second source is `phishing-links-ACTIVE` of https://github.com/Phishing-Database/Phishing.Database
(commit 9cf962f541e19bf8c9440c0392421d6d628bbfd0, 24 December 2026).

The new URLs are not included: OpenPhish data may be used for non-commercial research but not shared. The lists
were collected on 23 December 2026. Never open the phishing URLs. For `results/new_urls_without_final_slash`,
the final "/" was removed from every new URL.

Results may differ slightly between machines. Allow about 4 GB of memory per run.

## Results with original and corrected labels (%, mean ± standard deviation over five seeds)
| Setting | Model | Features | Accuracy, original | Accuracy, corrected | Phishing recall, original | Phishing recall, corrected |
|---|---|---|---|---|---|---|
| Random split | MLP | char | 97.64 ± 0.06 | 98.44 ± 0.03 | 91.58 ± 0.50 | 94.39 ± 0.43 |
| Random split | LogReg | char | 96.24 ± 0.04 | 97.78 ± 0.04 | 84.14 ± 0.43 | 90.52 ± 0.28 |
| Random split | NaiveBayes | char | 85.62 ± 0.10 | 90.98 ± 0.06 | 67.69 ± 0.26 | 70.61 ± 0.12 |
| Random split | MLP | word | 95.13 ± 0.06 | 96.25 ± 0.06 | 78.55 ± 1.47 | 81.36 ± 0.68 |
| Random split | LogReg | word | 93.85 ± 0.03 | 95.87 ± 0.05 | 68.99 ± 0.53 | 78.13 ± 0.27 |
| Random split | LightGBM | word | 94.28 ± 0.05 | 95.19 ± 0.03 | 70.25 ± 0.43 | 73.84 ± 0.28 |
| Random split | NaiveBayes | word | 89.72 ± 0.05 | 93.41 ± 0.09 | 59.32 ± 0.19 | 73.38 ± 0.40 |
| No prefix | MLP | char | 93.42 ± 0.10 | 97.35 ± 0.05 | 78.76 ± 2.42 | 93.03 ± 0.26 |
| No prefix | LogReg | char | 91.61 ± 0.05 | 95.93 ± 0.05 | 69.49 ± 0.48 | 89.20 ± 0.22 |
| No prefix | NaiveBayes | char | 81.06 ± 0.15 | 88.07 ± 0.08 | 55.57 ± 0.11 | 67.76 ± 0.29 |
| No prefix | MLP | word | 90.59 ± 0.11 | 95.04 ± 0.03 | 55.00 ± 1.46 | 77.81 ± 0.62 |
| No prefix | LogReg | word | 89.81 ± 0.03 | 94.55 ± 0.08 | 51.99 ± 1.10 | 75.98 ± 0.31 |
| No prefix | LightGBM | word | 87.28 ± 0.06 | 92.21 ± 0.11 | 37.92 ± 0.58 | 68.66 ± 0.56 |
| No prefix | NaiveBayes | word | 87.39 ± 0.03 | 92.87 ± 0.09 | 45.50 ± 0.39 | 71.73 ± 0.38 |
| Unseen domain | MLP | char | 86.51 ± 1.10 | 90.82 ± 1.02 | 66.25 ± 5.38 | 82.73 ± 4.08 |
| Unseen domain | LogReg | char | 86.36 ± 1.33 | 91.13 ± 0.76 | 62.10 ± 5.91 | 79.61 ± 3.41 |
| Unseen domain | NaiveBayes | char | 78.55 ± 1.77 | 85.59 ± 0.94 | 51.75 ± 6.36 | 59.91 ± 2.80 |
| Unseen domain | MLP | word | 81.73 ± 1.73 | 86.05 ± 2.01 | 48.49 ± 3.82 | 68.99 ± 3.83 |
| Unseen domain | LogReg | word | 82.18 ± 1.93 | 86.02 ± 1.97 | 44.30 ± 5.42 | 66.87 ± 4.16 |
| Unseen domain | LightGBM | word | 81.84 ± 1.94 | 85.89 ± 1.83 | 30.22 ± 6.50 | 57.58 ± 4.05 |
| Unseen domain | NaiveBayes | word | 80.84 ± 1.72 | 86.51 ± 1.31 | 35.18 ± 6.75 | 62.01 ± 3.71 |

## Models trained on the original labels (%)
"Apparent" is measured against the original labels and "actual" against the corrected labels.

| Setting | Model | Features | Accuracy, apparent | Accuracy, actual | Phishing recall, apparent | Phishing recall, actual |
|---|---|---|---|---|---|---|
| Random split | LogReg | char | 96.24 ± 0.04 | 85.30 ± 0.07 | 84.14 ± 0.43 | 46.95 ± 0.46 |
| Random split | MLP | char | 97.64 ± 0.06 | 85.17 ± 0.04 | 91.58 ± 0.50 | 49.19 ± 0.56 |
| Random split | LogReg | word | 93.85 ± 0.03 | 83.31 ± 0.04 | 68.99 ± 0.53 | 33.17 ± 0.58 |
| No prefix | LogReg | char | 91.61 ± 0.05 | 83.69 ± 0.14 | 69.49 ± 0.48 | 42.76 ± 0.73 |
| No prefix | LogReg | word | 89.81 ± 0.03 | 83.09 ± 0.29 | 51.99 ± 1.10 | 29.33 ± 1.26 |
| Unseen domain | LogReg | char | 86.36 ± 1.33 | 79.67 ± 1.92 | 62.10 ± 5.91 | 40.96 ± 2.71 |
| Unseen domain | MLP | char | 86.51 ± 1.10 | 78.63 ± 1.85 | 66.25 ± 5.38 | 41.14 ± 1.95 |
| Unseen domain | LogReg | word | 82.18 ± 1.93 | 76.64 ± 1.99 | 44.30 ± 5.42 | 26.92 ± 1.97 |

## Replaced run
The first run of the character-level neural network with the original labels, seed 42, unseen domains, gave
84.92% accuracy. Two later runs, one with each experiment script, both gave 85.82% with identical confusion
matrices, so the later result is used. The cause of the difference is unknown. The first result is kept in
`results/replaced_run/`.

## Contents
- `label_correction.py`: corrects the labels by row position
- `dataset_audit.py`: checks for label conflicts, formatting differences and shared domains
- `corrected_experiments.py`, `repeated_experiments.py`: experiments with corrected and original labels
- `keras_experiments.py`: shared functions and the earlier 50-epoch run on the original labels
- `proposed_model.py`: HP-CNN and its comparison with simpler models on held-out new URLs
- `model_comparison.py`, `comparison_statistics.py`: further deep learning models, second source and statistical tests
- `threshold_check.py`: sets the 5% threshold on one half of the benign domains and tests it on the other half
- `build_second_source.py`: prepares the second phishing source
- `format_experiments.py`: the CNN and the format-robust pipelines
- `results.zip`: folder `results/` with the audit results and the metrics and confusion matrix of every run
- `original/`: the first author's initial scripts
