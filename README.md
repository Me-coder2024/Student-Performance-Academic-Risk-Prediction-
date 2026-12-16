# Student performance and academic risk

I compared models for predicting a student’s final score and identifying academic risk.

The same student record supports two predictions. Regression estimates final_score. Classification predicts at_risk. A small error in the estimated score does not tell us how often the classifier misses an at-risk student.

## Dataset

The [Parul University AI Hackathon](https://www.kaggle.com/competitions/parul-university-ai-hackathon) notebook reports 1,500 training rows with 14 columns and 500 test rows with 12 columns. The two extra training columns are the prediction targets. The notebook reads `train.csv`, `test.csv` and `sample_submission.csv` from the Kaggle competition directory. Check the competition terms before redistributing those files.

## Approach

The notebook fills missing math scores and study hours with medians, clips Python scores at the fifth and ninety-fifth percentiles, encodes categorical variables and scales the model inputs. It compares linear models with tree ensembles for the score prediction and uses stratified folds for risk classification.

## Results

These values come from the saved notebook outputs. The regression comparison uses Ridge as the reference. Lower root mean squared error is better.

| Regression model | Cross-validation RMSE |
| --- | ---: |
| Ridge | 4.90 ± 0.15 |
| ElasticNet | 4.8984 ± 0.1467 |
| XGBoost | 5.1779 ± 0.1454 |
| Random forest | 5.27 ± 0.22 |

Ridge and ElasticNet are effectively tied at the precision reported for Ridge. The spread across folds is much larger than their apparent difference.

For the separate risk task, logistic regression recorded a cross-validation F1 of **0.615 ± 0.029**. A collection of flagged cases would need a recall and precision breakdown before it could guide student support.

## Repository guide

- [hackthron-ai-ml-krish.ipynb](./hackthron-ai-ml-krish.ipynb)
- [krish_kumar_gupta.pdf](./krish_kumar_gupta.pdf)

## Limitations and next steps

The notebook combines train and test rows during preparation and fits the scaler before cross-validation. Fit transformations within each training fold and compare against a mean predictor and a majority-class classifier before interpreting small differences.
