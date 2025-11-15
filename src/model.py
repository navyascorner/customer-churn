# src/model_rf.py

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from .config import num_cols, cat_cols, BEST_RF_PARAMS, SEED

def get_rf_pipeline():

    print('Defining encoders')
    num_trans = "passthrough"
    cat_trans = Pipeline([("encoder", OrdinalEncoder())])

    print('Defining preprocessor')
    preprocessor = ColumnTransformer([("num", num_trans, num_cols),
                                      ("cat", cat_trans, cat_cols),])
    
    print('Defining smote pipeline')
    pipe = ImbPipeline([("preprocess", preprocessor),
                        ("smote", SMOTE(random_state=SEED)),
                        ("clf", RandomForestClassifier(max_depth=BEST_RF_PARAMS["clf__max_depth"],
                                                       min_samples_split=BEST_RF_PARAMS["clf__min_samples_split"],
                                                       n_estimators=BEST_RF_PARAMS["clf__n_estimators"],
                                                       random_state=SEED,n_jobs=-1,),),])
    
    print('Exiting definitions of pipelines')
    return pipe
