# attrition_xgb_compare.py
import time
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, RandomizedSearchCV, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import seaborn as sns

from imblearn.over_sampling import SMOTE


def load_data(path="Employee_Performance_Retention.csv"):
    df = pd.read_csv(path)
    return df

def preprocess(df, target_col="Attrition"):
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    df[target_col] = df[target_col].astype(str).str.strip().str.lower()
    df[target_col] = df[target_col].map({"yes":1, "y":1, "true":1, "1":1, "no":0, "n":0, "false":0, "0":0})
    if df[target_col].isnull().any():
        raise ValueError("Target column has values that couldn't be mapped to 0/1. Inspect your target values.")

    num_cols = df.select_dtypes(include=['int64','float64']).columns.tolist()
    num_cols = [c for c in num_cols if c != target_col]
    for c in num_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())

    cat_cols = df.select_dtypes(include=['object','category']).columns.tolist()
    cat_cols = [c for c in cat_cols if c != target_col]
    for c in cat_cols:
        df[c] = df[c].fillna("Missing")

    return df, num_cols, cat_cols

def build_preprocessor(num_cols, cat_cols):
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, num_cols),
        ('cat', categorical_transformer, cat_cols)
    ])
    return preprocessor

def sample_split(df, target_col="Attrition", test_size=0.2, random_state=42, balance=False):
    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=test_size, random_state=random_state)
    if balance:
        sm = SMOTE(random_state=random_state)
        X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
        return X_train_res, X_test, y_train_res, y_test
    return X_train, X_test, y_train, y_test

def evaluate_model(model, X_test_trans, y_test, model_name):
    preds = model.predict(X_test_trans)
    try:
        probs = model.predict_proba(X_test_trans)[:,1]
    except:
        probs = None

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, zero_division=0)
    roc = roc_auc_score(y_test, probs) if probs is not None else None
    print(f"--- {model_name} ---")
    print("Accuracy:", round(acc,4))
    print("F1 score:", round(f1,4))
    if roc is not None:
        print("ROC AUC:", round(roc,4))
    print(classification_report(y_test, preds, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_test, preds))
    return {"model": model_name, "accuracy": acc, "f1": f1, "roc_auc": roc}

def tune_xgb(X_train, y_train, preprocessor, n_iter=30, cv=3, random_state=42):
    xgb_clf = xgb.XGBClassifier(
    objective='binary:logistic',
    use_label_encoder=False,
    eval_metric='logloss',
    tree_method='gpu_hist',   
    predictor='gpu_predictor'
)
    pipe = Pipeline(steps=[('preproc', preprocessor), ('clf', xgb_clf)])

    param_dist = {
        'clf__n_estimators': [50,100,200,400],
        'clf__max_depth': [3,4,6,8],
        'clf__learning_rate': [0.01,0.05,0.1,0.2],
        'clf__subsample': [0.6,0.8,1.0],
        'clf__colsample_bytree': [0.6,0.8,1.0],
        'clf__reg_alpha': [0,0.1,0.5],
        'clf__reg_lambda': [1,2,5]
    }

    rs = RandomizedSearchCV(pipe, param_distributions=param_dist, n_iter=n_iter, scoring='f1', cv=cv, verbose=1, random_state=random_state, n_jobs=-1)
    start = time.perf_counter()
    rs.fit(X_train, y_train)
    end = time.perf_counter()
    print("XGBoost tuning done in {:.2f} sec".format(end-start))
    return rs.best_estimator_, rs.best_params_, end-start

def tune_rf(X_train, y_train, preprocessor, cv=3):
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    pipe = Pipeline(steps=[('preproc', preprocessor), ('clf', rf)])
    param_grid = {
        'clf__n_estimators': [100,200],
        'clf__max_depth': [None, 8, 12],
        'clf__min_samples_split': [2,5,10]
    }
    gs = GridSearchCV(pipe, param_grid=param_grid, scoring='f1', cv=cv, n_jobs=-1, verbose=1)
    start = time.perf_counter()
    gs.fit(X_train, y_train)
    end = time.perf_counter()
    print("Random Forest tuning done in {:.2f} sec".format(end-start))
    return gs.best_estimator_, gs.best_params_, end-start

def tune_svm(X_train, y_train, preprocessor, cv=3):
    svc = SVC(probability=True, random_state=42)
    pipe = Pipeline(steps=[('preproc', preprocessor), ('clf', svc)])
    param_grid = {
        'clf__C': [0.1,1,10],
        'clf__kernel': ['rbf','linear'],
        'clf__gamma': ['scale','auto']
    }
    gs = GridSearchCV(pipe, param_grid=param_grid, scoring='f1', cv=cv, n_jobs=-1, verbose=1)
    start = time.perf_counter()
    gs.fit(X_train, y_train)
    end = time.perf_counter()
    print("SVM tuning done in {:.2f} sec".format(end-start))
    return gs.best_estimator_, gs.best_params_, end-start

def explain_with_shap(model_pipeline, X_sample, feature_names, top_n=10, title="SHAP summary"):

    preproc = model_pipeline.named_steps['preproc']
    clf = model_pipeline.named_steps['clf']

    X_trans = preproc.transform(X_sample)
    try:
        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(X_trans)
        plt.title(title)
        shap.summary_plot(shap_values, X_trans, feature_names=feature_names, show=True)
    except Exception as e:
        print("SHAP TreeExplainer failed:", e)
        try:
            explainer = shap.KernelExplainer(model_pipeline.predict_proba, shap.sample(X_trans, 100))
            shap_values = explainer.shap_values(shap.sample(X_trans, 100))
            shap.summary_plot(shap_values, shap.sample(X_trans, 100), feature_names=feature_names)
        except Exception as ex:
            print("KernelExplainer also failed:", ex)

def get_feature_names(preprocessor, df_num_cols, df_cat_cols):
    num_features = df_num_cols
    cat_features = []
    if len(df_cat_cols) > 0:
        oh = preprocessor.named_transformers_['cat'].named_steps['onehot']
        cat_names = oh.get_feature_names_out(df_cat_cols)
        cat_features = list(cat_names)
    return num_features + cat_features

if __name__ == "__main__":
    df = load_data("Employee_Performance_Retention.csv")  # put your CSV path here

    df, num_cols, cat_cols = preprocess(df, target_col="Attrition")
    print("Numeric cols:", num_cols)
    print("Categorical cols:", cat_cols)

    X_train, X_test, y_train, y_test = sample_split(df, target_col="Attrition", test_size=0.2, balance=False)

    preprocessor = build_preprocessor(num_cols, cat_cols)

    # 3) Tune and train XGBoost
    xgb_model, xgb_best_params, xgb_time = tune_xgb(X_train, y_train, preprocessor, n_iter=30, cv=3)
    print("Best XGBoost params:", xgb_best_params)

    rf_model, rf_best_params, rf_time = tune_rf(X_train, y_train, preprocessor, cv=3)
    print("Best RF params:", rf_best_params)

    svm_model, svm_best_params, svm_time = tune_svm(X_train, y_train, preprocessor, cv=3)
    print("Best SVM params:", svm_best_params)

    results = []
    results.append(evaluate_model(xgb_model, X_test, y_test, "XGBoost"))
    results.append(evaluate_model(rf_model, X_test, y_test, "RandomForest"))
    results.append(evaluate_model(svm_model, X_test, y_test, "SVM"))

    results_df = pd.DataFrame(results)
    results_df['train_time_sec'] = [xgb_time, rf_time, svm_time]
    print("\nSummary results:")
    print(results_df[['model','accuracy','f1','roc_auc','train_time_sec']])

    sample_X = X_test.sample(n=min(200, len(X_test)), random_state=42)
    feature_names = get_feature_names(preprocessor, num_cols, cat_cols)

    print("\nGenerating SHAP for XGBoost (may open interactive plots)...")
    explain_with_shap(xgb_model, sample_X, feature_names, title="XGBoost SHAP Summary")

    print("\nGenerating SHAP for RandomForest...")
    explain_with_shap(rf_model, sample_X, feature_names, title="RandomForest SHAP Summary")

    print("\nSVM interpretability note: SVM (especially with RBF) is less directly interpretable. Use LIME or KernelSHAP for local explanations if needed.")
