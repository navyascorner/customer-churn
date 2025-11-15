#imports
import pandas as pd
from .config import TRAIN_FILE, TEST_FILE, TARGET_COL

def load_data():
    print('Entering data.py')
    train_df = pd.read_csv(TRAIN_FILE)
    #print(train_df.head(2))
    test_df  = pd.read_csv(TEST_FILE)
    #print(test_df.head(2))

    #datatype corrections
    train_df["SeniorCitizen"] = train_df["SeniorCitizen"].astype("object")
    test_df["SeniorCitizen"]  = test_df["SeniorCitizen"].astype("object")
    train_df["TotalCharges"] = pd.to_numeric(train_df["TotalCharges"], errors="coerce")
    test_df["TotalCharges"]  = pd.to_numeric(test_df["TotalCharges"], errors="coerce")
    train_df["TotalCharges"] = train_df["TotalCharges"].fillna(train_df["TotalCharges"].median())
    test_df["TotalCharges"]  = test_df["TotalCharges"].fillna(test_df["TotalCharges"].median())

    #target encoding
    train_df[TARGET_COL] = train_df[TARGET_COL].map({"Yes": 1, "No": 0})
    test_df[TARGET_COL]  = test_df[TARGET_COL].map({"Yes": 1, "No": 0})

    #splitting into training and test sets
    X_train = train_df.drop(TARGET_COL, axis=1)
    y_train = train_df[TARGET_COL]
    X_test = test_df.drop(TARGET_COL, axis=1)
    y_test = test_df[TARGET_COL]
    print('Sample row from training data:')
    print(X_train.head(1))
    print('Sample row from target of it:')
    print(y_train.head(1))
    print('Exiting data.py')

    return X_train, y_train, X_test, y_test