# Predicting 30-day hospital readmission with gradient boosted trees

A study on public data from 130 US hospitals: can a score rank discharged
patients by readmission risk, so a care team knows whom to call first? We
train a logistic-regression baseline and gradient boosted trees, validate
them by patient, and read the results honestly: the trees beat the baseline
by a small margin, and the score leans on past use of the hospital.

This is a study on a real, public data set. It is not client work, and it is
not a CODAXO deployment.

## The question

A patient who returns within 30 days of discharge costs the hospital and is
often a bad sign for the patient. A care team cannot call every patient, so
a score that ranks patients by risk tells the team whom to call first. The
question is how well such a score can rank, whether its probabilities can be
read as risks, and where it fails.

**This is not a clinical tool and not medical advice.** The model was never
validated in any hospital. **Importance is association, not cause**: when a
column matters to the model, it helps predict readmission in this data; it
does not mean changing it would change anyone's outcome.

## The data

The **Diabetes 130-US Hospitals for Years 1999-2008** data set, from the
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
(DOI [10.24432/C5230J](https://doi.org/10.24432/C5230J)), published under the
[Creative Commons Attribution 4.0 license](https://creativecommons.org/licenses/by/4.0/legalcode).
Citation: Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). Diabetes
130-US Hospitals for Years 1999-2008 [Dataset]. UCI Machine Learning
Repository. https://doi.org/10.24432/C5230J. The data set was introduced in
Strack et al. (2014), ["Impact of HbA1c Measurement on Hospital Readmission
Rates"](https://doi.org/10.1155/2014/781670), BioMed Research International.
The paper states the data were de-identified under the US HIPAA rules. This
is public data, not client work.

The file holds 101,766 encounters of 71,518 patients with diabetes. After
removing deaths and hospice discharges, 99,343 encounters remain, and 11.4 %
are readmissions within 30 days. A model that always says "no" is right
88.6 % of the time and useless, so we do not report accuracy. We split by
patient, never by row: 20 % of patients form the test set (19,821
encounters, base rate 11.1 %), and no patient appears on both sides.

![Bar chart of the outcome after filtering: 11,314 readmissions within 30 days out of 99,343 encounters.](figures/class-balance.webp)

## Results

On the test set:

| model | ROC AUC | PR AUC | Brier |
|---|---|---:|---:|
| gradient boosting | 0.6722 | 0.2379 | 0.0936 |
| logistic regression | 0.6585 | 0.2128 | 0.0950 |
| base rate only | 0.5000 | 0.1113 | 0.0989 |

Both models beat chance, and not by much: a ROC AUC of 0.6722 means a
randomly picked readmitted encounter outranks a non-readmitted one about two
times in three. The trees beat the baseline by 0.014 in ROC AUC. With 11.1 %
positives, the precision-recall view matters more: average precision 0.2379
is a little over twice the base rate, and the top tenth of test encounters
by score holds 27.7 % readmissions.

![ROC curves (0.672 vs 0.658) and precision-recall curves (0.238 vs 0.213) against a base rate of 0.111.](figures/roc-pr-curves.webp)

The probabilities read as probabilities: the trees predict 0.039 against
0.040 observed at the bottom and 0.274 against 0.277 at the top.

![Calibration plot over ten bins: the gradient boosting points sit close to the diagonal from 0.04 to 0.27.](figures/calibration.webp)

## Error analysis and limits

- The ranking is weakest for patients aged 80 and over (ROC AUC 0.629), for
  discharges to a nursing or care facility (0.602), and inside each band of
  prior inpatient visits (0.57 to 0.64): most of the signal is the visit
  count itself.
- Confident misses (759 readmitted encounters in the lowest 20 % of scores)
  almost never had a prior-year inpatient visit; confident false alarms
  (2,638 of 70,415) mostly had long histories. The score misses
  readmissions that come without a history and over-rates long ones.
- Three targeted changes were judged on five patient folds and none passed
  the fixed bar, so the final model is the original one. Test ROC AUC is
  0.672 (95 % interval 0.659 to 0.686); the gain over the baseline is small
  but clear of noise.
- Old data (US hospitals, 1999 to 2008), administrative columns only, one
  test split: in a new setting the work would start again, with local coding,
  a recent period, and a prospective check before anyone relies on it.

![Permutation importance: discharge destination (0.062) and prior-year inpatient visits (0.061) dominate; every other column moves the AUC by less than 0.01.](figures/permutation-importance.webp)

## How to run

Python 3.14.4. Training needs no GPU; the full chain takes about five and a
half minutes.

```bash
python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt
.venv/bin/python -m readmit all
.venv/bin/python -m pytest -q
```

`all` runs `fetch` (downloads the UCI zip into `data/` and checks its
SHA-256), `prepare`, `train`, `evaluate`, `iterate`, `figures` and `final`
in order. `evaluate` writes `results/metrics.json`. One test re-runs the
whole chain into a temporary folder and checks that `metrics.json` and every
figure come out byte for byte the same. Add `--save-weights` to also keep
both fitted models under `data/models/`; it is off by default.

## Full write-up

- English: <https://codaxo.ai/en/insights/predicting-hospital-readmission-python/>
- French: <https://codaxo.ai/fr/insights/predicting-hospital-readmission-python/>

Built by CODAXO. [codaxo.ai](https://codaxo.ai)
