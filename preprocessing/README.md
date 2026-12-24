# Member 2 — Data Preprocessing

Build a reproducible preprocessing module.

Requirements:
- Validate expected columns and target.
- Handle missing values using a documented method.
- Check duplicates and invalid values.
- Separate features (`X`) and target (`y`).
- Split into training and testing sets with a fixed `random_state`; use stratification where appropriate.
- Fit the scaler on training features only, then transform test features.
- Save/reuse the fitted preprocessing object or scaler for inference.
- Prevent data leakage.

Coordinate the preprocessing interface with Member 3 before finalizing function names.
