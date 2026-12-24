# AquaPredict – KNN Model

## 1. Project Overview

AquaPredict is a machine-learning project that predicts water potability using nine water-quality parameters.

Member 3 is responsible for KNN model training, hyperparameter selection, model evaluation and model saving.

## 2. Model Information

- Algorithm: K-Nearest Neighbors (KNN)
- Task: Binary Classification
- Input features: 9
- Target variable: Potability
- Training samples: 2,620
- Testing samples: 656
- Train/test ratio: 80/20
- Random state: 42
- Cross-validation: 5-fold StratifiedKFold
- Selection metric: Macro F1-score

## 3. Input Features

The model requires these nine features in the following order:

1. pH
2. Hardness
3. Solids
4. Chloramines
5. Sulfate
6. Conductivity
7. Organic_carbon
8. Trihalomethanes
9. Turbidity

Target:
- Potability: 0 = Not Potable
- Potability: 1 = Potable

## 4. Preprocessing

The KNN training pipeline contains:

1. Missing-value imputation using the median.
2. Feature scaling using StandardScaler.
3. KNN classification.

The preprocessing pipeline is fitted within each cross-validation training fold to prevent data leakage.

The final fitted pipeline is saved together with the KNN classifier.

## 5. Best Model Parameters

The best configuration selected through GridSearchCV:

- Number of neighbors: 7
- Distance metric: Manhattan
- Weighting: Uniform

## 6. Model Evaluation Results

Results on the untouched test dataset:

| Metric | Result |
|---|---:|
| Accuracy | 62.96% |
| Macro Precision | 59.93% |
| Macro Recall | 57.53% |
| Macro F1-score | 56.95% |
| Cross-validation Macro F1 | 60.35% |

### Confusion Matrix

| Actual / Predicted | Not Potable | Potable |
|---|---:|---:|
| Not Potable | 329 | 71 |
| Potable | 172 | 84 |

### Classification Report

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Not Potable | 0.66 | 0.82 | 0.73 |
| Potable | 0.54 | 0.33 | 0.41 |

## 7. Saved Files

- `model_training.py`: KNN training and hyperparameter tuning.
- `model_evaluation.py`: Evaluation metrics and classification report.
- `knn_model.joblib`: Saved fitted preprocessing and KNN pipeline.
- `../results/metrics.json`: Exported evaluation results.

## 8. Prediction Interface

The saved model accepts nine raw water-quality measurements in the exact feature order specified above.

The model automatically performs missing-value imputation and scaling before prediction.

The Streamlit application should load `knn_model.joblib` and call its `predict()` method directly. Do not apply the separate preprocessing artifact a second time.

## 9. Limitations

The model achieves 62.96% test accuracy. Potable-class recall is approximately 32.81%, meaning many actually potable samples are incorrectly classified.

Further model experimentation and validation are necessary.

This model is intended for educational and research purposes. It must not be used as a substitute for laboratory water-quality testing or official drinking-water safety certification.
