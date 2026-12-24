# AquaPredict — Water Quality Prediction Using Machine Learning

A team project for predicting the dataset's water potability label (0 = not potable, 1 = potable) using a K-Nearest Neighbors (KNN) classifier.

## Team work areas
- Member 1 — Dataset collection and exploratory data analysis: `dataset/`
- Member 2 — Data preprocessing: `preprocessing/`
- Member 3 — KNN training and evaluation: `model/`
- Member 4 — Streamlit application and integration: `app.py` and `pages/`

## Project setup
1. Install Python 3.10 or newer.
2. Clone this repository.
3. Create and activate a virtual environment.
4. Install dependencies: `pip install -r requirements.txt`
5. Place the Kaggle Water Potability CSV in `dataset/` (do not commit large or restricted files without checking team/course rules).
6. Follow each folder's README before implementing its module.

## Run the app
After model integration is complete:
```bash
streamlit run app.py
```

## Important integration contract
- The model must be trained only on training data.
- Fit preprocessing/scaling on training data only; apply the fitted transformation to test and user-input data.
- The Streamlit prediction page must use the same preprocessing/scaler pipeline as model training.
- Report actual evaluation results only; do not invent or pre-fill accuracy.
- This is an educational dataset-based prototype, not a laboratory water-safety certification.

## Collaboration
Use one branch per member and submit changes through Pull Requests. Avoid committing generated virtual environments, secrets, or large temporary files.
"# aqua-predict" 
"# aqua-predict" 
"# aqua-predict" 
"# aquaaaa" 
