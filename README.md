# Customer Churn Prediction

## Task
Predict customer churn based on historical demographic and service data.

## Overview
- This is an end-to-end project for predicting customer churn.
- It is a supervised learning problem (classification).

## Steps
1. Virtual environment is created. Please look at `reuirements.txt` for related dependencies.
2. Data is cleaned and split into `train.csv` and `test.csv` in `notebooks/eda.ipynb` using deterministic seed control.
3. Baseline model is built in `notebooks/baseline.ipynb`.
4. All the paths are stored in `.env` which is not commited (mentioned in `.gitignore`).
5. Test metric like F1 score is used due to class imbalance.
6. Experimentation is done using preprocessing pipelines with SMOTE, model pipelines for LogReg, XGBoost, LinearSVM, LightGBM and RandomForest with k-fold CV in `models.ipynb`.
7. Each model is tracked with MLFlow.
8. Retraining is done with the best model on entire training set and final metrics are generated with the test set.
9. `src` folder is created with `config.py` for getting the paths, `data.py` for loading the data from the paths, `model.py` for pipeline and `train.py` for training.
10. This is all called from cmd line using `Makefile` for better reproducibility and easier deployment.
11. Tests are added for config, data and pipeline and are tested using `pytest`.