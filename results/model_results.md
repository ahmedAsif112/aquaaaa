# AquaPredict – KNN Model Results

## Dataset
- Total samples: 3,276
- Input features: 9
- Target: Potability
- Training samples: 2,620
- Testing samples: 656

## Best KNN Parameters
- Number of neighbors: 7
- Distance metric: Manhattan
- Weighting: Uniform
- Cross-validation: 5-fold
- Selection metric: Macro F1-score

## Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 62.96% |
| Macro Precision | 59.93% |
| Macro Recall | 57.53% |
| Macro F1-score | 56.95% |
| Cross-validation Macro F1 | 60.35% |

## Confusion Matrix

| Actual / Predicted | Not Potable | Potable |
|---|---:|---:|
| Not Potable | 329 | 71 |
| Potable | 172 | 84 |

## Conclusion

The optimized KNN model performed better than the initial KNN configuration. Manhattan distance with seven neighbors and uniform weighting achieved the best cross-validation score.

However, the model has limited recall for potable samples. Further experimentation with class balancing and alternative classification algorithms is necessary before considering it suitable for practical water-quality assessment.

This model is intended for educational and research purposes, not drinking-water safety certification.