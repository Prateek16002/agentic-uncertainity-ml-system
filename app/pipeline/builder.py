import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import numpy as np

def load_data(dataset_path: str, target_column: str):
    df = pd.read_csv(dataset_path)
    X = df.drop(columns=[target_column])
    y = df[target_column]

    # encode categorical columns
    for col in X.select_dtypes(include="object").columns:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    if y.dtype == object:
        y = LabelEncoder().fit_transform(y)

    return train_test_split(X, y, test_size=0.2, random_state=42)

def build_and_train(config: dict, dataset_path: str, target_column: str):
    X_train, X_test, y_train, y_test = load_data(dataset_path, target_column)

    model_name = config.get("model", "random_forest")

    if model_name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=config.get("n_estimators", 100),
            max_depth=config.get("max_depth", None),
            random_state=42
        )
    elif model_name == "xgboost":
        model = GradientBoostingClassifier(
            n_estimators=config.get("n_estimators", 100),
            learning_rate=config.get("learning_rate", 0.1),
            random_state=42
        )
    else:
        model = LogisticRegression(max_iter=1000, random_state=42)

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)

    return pipeline, X_test, y_test, score
