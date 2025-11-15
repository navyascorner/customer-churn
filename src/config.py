#imports
import os
from dotenv import load_dotenv

#getting paths from .env
load_dotenv(override=True)
#os.chdir('..') #----> ONLY REMOVE COMMENT IF RUNNING FROM SCRATCH
TRAIN_FILE = os.environ.get('PATH_DATA_TRAIN')
TEST_FILE = os.environ.get('PATH_DATA_TEST')
SEED = int(os.getenv("SEED", 42))

#checking
print('Paths loaded from .env')
#print(TRAIN_FILE)
#print(TEST_FILE)

# target column
TARGET_COL = "Churn"

# numeric and categorical column lists
num_cols = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

cat_cols = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

BEST_RF_PARAMS = {
    "clf__max_depth": 10,
    "clf__min_samples_split": 2,
    "clf__n_estimators": 500,
}

print('Exiting config.py')