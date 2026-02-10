# customer_churn.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb

# -------------------------
# Load Dataset
# -------------------------
def load_data(path):
    df = pd.read_csv(path)
    return df


# -------------------------
# Preprocessing
# -------------------------
def preprocess(df):
    # Drop customerID if exists
    if "customerID" in df.columns:
        df = df.drop("customerID", axis=1)

    # Convert TotalCharges to numeric if needed
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

    # Encode categorical columns
    le = LabelEncoder()
    for col in df.select_dtypes(include="object").columns:
        df[col] = le.fit_transform(df[col])

    return df


# -------------------------
# Split Data
# -------------------------
def split_data(df, target="Churn"):
    X = df.drop(target, axis=1)
    y = df[target]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return train_test_split(X_scaled, y, test_size=0.2, random_state=42)


# -------------------------
# Logistic Regression Model
# -------------------------
def train_logistic(X_train, y_train):
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    return model


# -------------------------
# LightGBM Model
# -------------------------
def train_lightgbm(X_train, y_train):
    model = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=-1
    )
    model.fit(X_train, y_train)
    return model


# -------------------------
# Evaluation
# -------------------------
def evaluate(model, X_test, y_test):
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    print("Accuracy:", accuracy_score(y_test, preds))
    print("ROC AUC:", roc_auc_score(y_test, probs))
    print(classification_report(y_test, preds))


# -------------------------
# Main
# -------------------------
if __name__ == "__main__":
    data_path = "data/customer_churn.csv"   # change path if needed
    df = load_data(data_path)
    df = preprocess(df)

    X_train, X_test, y_train, y_test = split_data(df)

    print("\n--- Logistic Regression ---")
    log_model = train_logistic(X_train, y_train)
    evaluate(log_model, X_test, y_test)

    print("\n--- LightGBM ---")
    lgb_model = train_lightgbm(X_train, y_train)
    evaluate(lgb_model, X_test, y_test)
