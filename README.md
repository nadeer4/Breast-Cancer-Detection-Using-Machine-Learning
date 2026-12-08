# Breast Cancer Detection: Diagnosing a Failed Model and Building a Screening Classifier

Classifying breast tumours as **benign** or **malignant** from nine cell measurements. The project starts by finding out why an SVM scored 65.7% by calling *every* tumour benign. It then rebuilds the analysis around what matters in screening: **not missing cancers**.

**Tools:** Python · pandas · scikit-learn · matplotlib · seaborn

> ⚠️ A learning project on a small historical dataset, not a medical device. It must not be used to diagnose anyone.

## Results at a glance

| | Final model: Logistic Regression + screening cut-off |
|---|---|
| Cancers caught on the held-out test set | **47 of 48** (recall 0.98) |
| False alarms | **4 of 92** benign tumours |
| Test accuracy / ROC-AUC | 96.4% / 0.995 |
| Later patients (trained on 1989–90, tested on 1991) | **28 of 28** cancers caught, 3 false alarms out of 89 |

## The story in four charts

### 1. The original SVM failure was a data problem, not a model problem

![SVM fix](images/svm_fix.png)

The first version of this project replaced missing values with `-99999`, while every real score is between 1 and 10. An SVM's default kernel width (`gamma='scale'`) depends on the overall variance of the data. The placeholders inflated that variance from 8.4 to about 25.8 million, which made `gamma` roughly 3 million times too small. The kernel then saw every pair of tumours as equally similar, so the model fell back to predicting "benign" for everyone. **Filling the 16 gaps with the median, and changing nothing else, fixes it.**

### 2. Done properly, every model performs well, so the cut-off is the real decision

Four models were tuned in scikit-learn pipelines (median imputation → scaling → model) with **repeated stratified cross-validation** (5 folds × 10 repeats), scored on **F2**, which weights recall twice as heavily as precision:

| Model | CV recall | CV precision | CV ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.947 | 0.960 | **0.995** |
| KNN (k = 3, distance-weighted) | 0.968 | 0.958 | 0.991 |
| SVM (C = 10, γ = 1) | **0.995** | 0.892 | 0.990 |
| Random Forest (depth 3) | 0.982 | 0.945 | 0.991 |

All four score about 0.99 ROC-AUC. Logistic Regression ranks tumours best and is the easiest to explain, but at the default cut-off of 0.5 it misses 4 of 48 test cancers. That points to the cut-off, not the model.

![Cut-off trade-off](images/cutoff_tradeoff.png)

The cut-off was chosen **on training data only**, using out-of-fold predictions: the highest value that still catches ≥ 99% of malignant tumours. That turned out to be **0.09**.

### 3. On the untouched test set: 3 more cancers caught for 1 extra false alarm

![Confusion matrices](images/confusion_matrices.png)

The one remaining miss scores like a typical benign tumour on most features, and **all four models** classify it as benign. Some cancers don't look abnormal on these nine measures, and no cut-off can fix that without flagging large numbers of benign cases.

### 4. The model is interpretable

![Odds ratios](images/odds_ratios.png)

Each extra point of bare nuclei, mitoses or clump thickness multiplies the odds of malignancy by about 1.5. Mitoses has a large per-point effect but stays at 1 for 83% of tumours, so it matters for fewer patients. Cell size and shape uniformity look weak individually because they're highly correlated (r = 0.91) and share their effect.

## Robustness checks

- **Time-based validation.** The rows are in date order, in eight documented batches (1989–1991). Every model was retrained on the first six batches and tested on the last two (117 later patients). All held up, and Logistic Regression caught all 28 later cancers with a perfect ranking (ROC-AUC 1.000).
- **Repeated sample IDs.** 100 rows share a sample ID with another row, so the same tumour could land in both training and validation data. Re-running cross-validation with folds grouped by ID changed recall and ROC-AUC by less than 0.01, so the scores aren't inflated.

## Approach

| Part | What was done |
|---|---|
| 1. Exploration | Class balance (65.5% benign), missing values (16, all in bare nuclei), chronological batches, repeated IDs, feature distributions by diagnosis, correlations |
| 2. Diagnosis | Reproduced the original results exactly, traced the SVM failure to the `-99999` placeholder through `gamma`, and confirmed the fix |
| 3. Modelling | Stratified 80/20 split; pipelines; grid search for 4 models with repeated stratified CV on F2 |
| 4. Test set | One-time evaluation of all tuned models: accuracy, recall, precision, ROC-AUC, confusion matrices |
| 5. Cut-off | Chose a screening cut-off from out-of-fold training predictions; examined the missed case |
| 6. Robustness | Time-based validation; grouped cross-validation by sample ID |
| 7. Interpretation | Logistic Regression odds ratios per 1-point increase |

## Limitations

- **Small, old, single-source data.** 699 hand-scored samples from one hospital, 1989–1991. Results may not transfer to other hospitals, scoring practices or modern imaging.
- **Small test set.** 48 malignant cases, so each miss moves recall by about 2 points.
- **Some cancers look benign on these features**, as the missed case shows.
- **Not clinically validated.** A real screening tool would need calibration checks, prospective validation and regulatory review.

## Repository structure

```
├── breast_cancer_detection.ipynb    # full analysis, with outputs
├── data/
│   ├── breast-cancer-wisconsin.data   # 699 samples
│   └── breast-cancer-wisconsin.names  # original documentation (incl. batch dates)
├── images/                          # README charts
├── scripts/
│   └── make_figures.py              # regenerates the README charts
├── requirements.txt
└── README.md
```

## How to run

```bash
git clone https://github.com/<your-username>/breast-cancer-detection.git
cd breast-cancer-detection
pip install -r requirements.txt
jupyter notebook breast_cancer_detection.ipynb   # run all cells (about 1–2 minutes)
python scripts/make_figures.py                    # optional: rebuild README charts
```

All randomness is fixed (`random_state=42`; the reproduction of the original uses its `random_state=8`).

## Data

[Breast Cancer Wisconsin (Original)](https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original), UCI Machine Learning Repository. Collected by Dr. William H. Wolberg, University of Wisconsin Hospitals, Madison.

| Column | Description |
|---|---|
| `id` | Sample code number (not used as a feature) |
| `clump_thickness` … `mitoses` | Nine cytology features, each scored 1 (most normal) to 10 (most abnormal): clump thickness, uniformity of cell size, uniformity of cell shape, marginal adhesion, single epithelial cell size, bare nuclei, bland chromatin, normal nucleoli, mitoses |
| `class` | 2 = benign (458), 4 = malignant (241) |

## Author

Romaisa Nadeem
