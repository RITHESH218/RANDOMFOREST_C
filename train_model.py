import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

# Load data
csv_path = "Titanic-Dataset.csv"
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"Dataset not found: {csv_path}")

df = pd.read_csv(csv_path)

# Features and target
features = ["Sex", "Age", "Pclass", "Fare"]
X = df[features]
y_raw = df["Ticket"]

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_raw)

numeric_features = ["Age", "Pclass", "Fare"]
categorical_features = ["Sex"]

# Train/test split (avoid stratify if some classes occur once)
class_counts = pd.Series(y).value_counts()
use_stratify = class_counts.min() >= 2
stratify_arg = y if use_stratify else None

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=stratify_arg
)

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=False)),
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features),
    ]
)

model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

clf = Pipeline(
    steps=[
        ("preprocess", preprocessor),
        ("model", model),
    ]
)

# Train
print("Training RandomForest model...")
clf.fit(X_train, y_train)

# Evaluate
y_pred = clf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save model and label encoder
out_path = "rf_ticket_model.pkl"
joblib.dump({"model": clf, "label_encoder": label_encoder}, out_path)
print(f"Saved model to {out_path}")
