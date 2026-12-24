# AquaPredict – Dataset Documentation

## 1. Dataset Information

- Dataset Name: Water Potability Dataset
- Source: Kaggle
- Dataset URL: https://www.kaggle.com/datasets/adityakadiwal/water-potability
- CSV File: water_potability.csv

## 2. Dataset Dimensions

- Total Records: 3,276
- Total Columns: 10
- Input Features: 9
- Target Column: Potability

## 3. Input Features

1. ph
2. Hardness
3. Solids
4. Chloramines
5. Sulfate
6. Conductivity
7. Organic_carbon
8. Trihalomethanes
9. Turbidity

## 4. Target Variable

Potability:

- 0 = Not Potable
- 1 = Potable

## 5. Missing Value Analysis

| Feature | Missing Values |
|---|---:|
| ph | 491 |
| Hardness | 0 |
| Solids | 0 |
| Chloramines | 0 |
| Sulfate | 781 |
| Conductivity | 0 |
| Organic_carbon | 0 |
| Trihalomethanes | 162 |
| Turbidity | 0 |
| Potability | 0 |

Total Missing Cells: 1,434.

Observation: Missing values are present in three features. Sulfate has the highest number of missing values.

## 6. Duplicate Analysis

- Total Duplicate Rows: 0

Observation: No duplicate records were found in the dataset.

## 7. Descriptive Statistics

Descriptive statistics were generated using Pandas describe().

The analysis includes:

- Count
- Mean
- Standard Deviation
- Minimum
- 25th Percentile
- Median
- 75th Percentile
- Maximum

The complete numerical summary is available in the EDA output.

## 8. Potability Distribution

| Class | Samples | Percentage |
|---|---:|---:|
| Not Potable (0) | 1,998 | 60.99% |
| Potable (1) | 1,278 | 39.01% |

Observation: The dataset contains more non-potable samples than potable samples.

## 9. Correlation Analysis

A correlation matrix was generated to examine relationships between numerical features.

Observation: Individual features show relatively weak linear correlation with the Potability target. This does not rule out nonlinear or combined relationships between features.

## 10. EDA Conclusion

The dataset contains 3,276 water samples and nine input features.

The initial analysis identified missing values in pH, Sulfate and Trihalomethanes. No duplicate records were found.

The target variable has a moderate class imbalance.

The dataset is ready for the preprocessing stage, where missing values will be handled and numerical features will be scaled for KNN.

## 11. EDA Status

- Dataset Loading: Completed
- Dataset Information: Completed
- Missing Value Analysis: Completed
- Duplicate Analysis: Completed
- Descriptive Statistics: Completed
- Potability Distribution: Completed
- Feature Distribution: Completed
- Correlation Analysis: Completed