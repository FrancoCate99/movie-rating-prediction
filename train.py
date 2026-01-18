import pandas as pd
import numpy as np
import pickle
import ast

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score


def count_items(x):
    """Parse list-like JSON strings and return number of elements."""
    try:
        items = ast.literal_eval(x)
        if isinstance(items, list):
            return len(items)
        return 0
    except Exception:
        return 0


def main():
    # 1) Load data
    df = pd.read_csv("data/tmdb_6000_movie_dataset.csv")
    print("Shape:", df.shape)

    # 2) Basic cleaning
    # has_homepage
    if "homepage" in df.columns:
        df["has_homepage"] = df["homepage"].notnull().astype(int)
    else:
        df["has_homepage"] = 0

    # runtime
    df["runtime"] = df["runtime"].fillna(df["runtime"].median())

    # release_year
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    df = df.dropna(subset=["release_date"])
    df["release_year"] = df["release_date"].dt.year

    # 3) Feature engineering for list-like columns (if they exist)
    for col in ["genres", "keywords", "production_companies", "production_countries", "spoken_languages"]:
        if col in df.columns:
            df[f"{col}_count"] = df[col].apply(count_items)
        else:
            df[f"{col}_count"] = 0

    # 4) Target: high_rating (classification)
    # IMPORTANT: don't use vote_average as a feature
    df = df.dropna(subset=["vote_average"])
    df["high_rating"] = (df["vote_average"] >= 7.0).astype(int)

    # 5) Feature set (no vote_average, no revenue)
    feature_cols = [
        "budget",
        "popularity",
        "vote_count",
        "runtime",
        "release_year",
        "has_homepage",
        "genres_count",
        "keywords_count",
        "production_companies_count",
        "production_countries_count",
        "spoken_languages_count",
    ]

    # Some datasets call id differently (id / tmdbId). We don't need it.
    df_model = df[feature_cols + ["high_rating"]].dropna()

    X = df_model[feature_cols]
    y = df_model["high_rating"]

    # 6) Split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    # 7) Scale
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # 8) Train model
    model = RandomForestClassifier(
        n_estimators=400,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_s, y_train)

    # 9) Evaluate
    val_pred = model.predict_proba(X_val_s)[:, 1]
    test_pred = model.predict_proba(X_test_s)[:, 1]
    auc_val = roc_auc_score(y_val, val_pred)
    auc_test = roc_auc_score(y_test, test_pred)

    print("Validation AUC:", auc_val)
    print("Test AUC:", auc_test)

    # 10) Save artifacts
    with open("model.bin", "wb") as f_out:
        pickle.dump((model, scaler, feature_cols), f_out)

    print("Saved model.bin successfully.")


if __name__ == "__main__":
    main()