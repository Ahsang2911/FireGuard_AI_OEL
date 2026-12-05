"""
data_ml.py  --  Module 2: Dataset and Machine Learning
Project: FireGuard AI - Smart Fire and Rescue Routing System

WHAT THIS FILE DOES
  1. Generates a 300-record Fire and Rescue dataset (dataset.csv)
  2. Cleans it (missing values, outliers, encoding)
  3. Splits it into TRAIN and TEST first, then scales using the train part only
  4. Trains a KNN classifier (risk) and a KNN regressor (response time).
     The best k is chosen with 5-fold cross-validation on the TRAIN part only.
     The TEST part is used once, at the end.
  5. Runs K-Means to group similar locations into low / medium / high risk areas
  6. Saves models, tables (results/) and graphs (graphs/)

HOW OTHER MODULES USE THIS FILE
  Module 3 (neural networks):
      from data_ml import load_split, FEATURE_COLUMNS
      train_df, test_df = load_split()          # same split as KNN, not scaled
  Module 4 (main.py):
      from data_ml import predict_new, predict_grid
      predict_new({...one emergency...})        # risk, time, cluster
      predict_grid(traffic=..., road=...)       # risk and time for every grid cell

RUN THIS FILE ONCE (python data_ml.py) to create all models and files.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report,
                             ConfusionMatrixDisplay, precision_recall_fscore_support,
                             roc_auc_score, mean_absolute_error, mean_squared_error,
                             r2_score, silhouette_score)

# ----------------------------------------------------------------------
# Settings (shared by every function)
# ----------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # folder where this file lives
GRAPH_FOLDER = os.path.join(BASE_DIR, "graphs")
RESULTS_FOLDER = os.path.join(BASE_DIR, "results")

GRID_SIZE = 10          # the service area is a 10 x 10 grid (cells 0..9)
STATION = (0, 0)        # default fire station cell (x, y)
KM_PER_CELL = 1.5       # one grid step = 1.5 km

WEATHER_MAP = {"Clear": 0, "Rain": 1, "Fog": 2, "Storm": 3}
ROAD_MAP = {"Good": 0, "Average": 1, "Poor": 2}
RISK_MAP = {"Low": 0, "Medium": 1, "High": 2}
RISK_NAMES = {0: "Low", 1: "Medium", 2: "High"}
EMERGENCY_TYPES = ["Building Fire", "Vehicle Fire", "Gas Leak", "Rescue"]
TIMES_OF_DAY = ["Morning", "Afternoon", "Evening", "Night"]
CLUSTER_NAMES = {0: "Low-risk area", 1: "Medium-risk area", 2: "High-risk area"}

# The 14 input columns, always in this order
FEATURE_COLUMNS = [
    "location_x", "location_y", "distance_km", "traffic_level", "weather", "road_condition",
    "emergency_type_Building Fire", "emergency_type_Gas Leak",
    "emergency_type_Rescue", "emergency_type_Vehicle Fire",
    "time_of_day_Afternoon", "time_of_day_Evening",
    "time_of_day_Morning", "time_of_day_Night",
]
TARGET_COLUMNS = ["risk_level", "response_time"]

# K-Means groups LOCATIONS by where they are and how hard they are to drive through.
# (weather is left out because it belongs to the event, not to the place)
CLUSTER_COLUMNS = ["location_x", "location_y", "traffic_level", "road_condition"]

K_VALUES = [1, 3, 5, 7, 9, 11, 15, 21, 31, 41]


def _path(folder, name):
    return os.path.join(folder, name)


def grid_distance_km(x, y, station=STATION):
    """Road distance in km from the station to cell (x, y): grid steps x 1.5 km."""
    return np.round((np.abs(np.asarray(x) - station[0]) + np.abs(np.asarray(y) - station[1]))
                    * KM_PER_CELL, 1)


# ----------------------------------------------------------------------
# 1. Generate the dataset
# ----------------------------------------------------------------------
def generate_dataset(n=300, seed=42):
    """Makes n fake emergencies. Distance comes from the grid position.
    A few missing values and wrong distances are added on purpose to be cleaned later."""
    np.random.seed(seed)

    x = np.random.randint(0, GRID_SIZE, n)
    y = np.random.randint(0, GRID_SIZE, n)
    df = pd.DataFrame({
        "location_x": x,
        "location_y": y,
        "distance_km": grid_distance_km(x, y),
        "traffic_level": np.random.randint(1, 11, n),
        "weather": np.random.choice(["Clear", "Rain", "Fog", "Storm"], n, p=[0.45, 0.25, 0.15, 0.15]),
        "road_condition": np.random.choice(["Good", "Average", "Poor"], n, p=[0.4, 0.4, 0.2]),
        "emergency_type": np.random.choice(EMERGENCY_TYPES, n),
        "time_of_day": np.random.choice(TIMES_OF_DAY, n),
    })

    weather_score = df["weather"].map(WEATHER_MAP)
    road_score = df["road_condition"].map(ROAD_MAP)
    emergency_score = df["emergency_type"].map(
        {"Building Fire": 3, "Gas Leak": 2, "Vehicle Fire": 1, "Rescue": 1})

    risk_score = (0.1 * df["distance_km"] + 0.4 * df["traffic_level"]
                  + weather_score + road_score + emergency_score
                  + np.random.normal(0, 0.8, n))
    df["risk_level"] = pd.cut(risk_score, bins=[-np.inf, 5.5, 8, np.inf],
                              labels=["Low", "Medium", "High"])

    time = (2 + 1.2 * df["distance_km"] + 0.8 * df["traffic_level"]
            + 1.5 * weather_score + 1.5 * road_score
            + np.random.normal(0, 2, n))
    df["response_time"] = np.round(time, 1)

    # Messy data on purpose (recording mistakes)
    df.loc[np.random.choice(n, 10, replace=False), "traffic_level"] = np.nan
    df.loc[np.random.choice(n, 8, replace=False), "road_condition"] = np.nan
    df.loc[np.random.choice(n, 4, replace=False), "distance_km"] = 90.0
    return df


# ----------------------------------------------------------------------
# 2. Clean the data
# ----------------------------------------------------------------------
def clean_data(df_raw):
    """Fills missing values, fixes outliers and turns words into numbers. No scaling here."""
    df = df_raw.copy()

    # Missing values
    df["traffic_level"] = df["traffic_level"].fillna(df["traffic_level"].median())
    df["road_condition"] = df["road_condition"].fillna(df["road_condition"].mode()[0])

    # Outliers in distance: find them with the IQR rule
    Q1 = df["distance_km"].quantile(0.25)
    Q3 = df["distance_km"].quantile(0.75)
    IQR = Q3 - Q1
    is_outlier = (df["distance_km"] < Q1 - 1.5 * IQR) | (df["distance_km"] > Q3 + 1.5 * IQR)
    print("Outliers found:", int(is_outlier.sum()))
    # Fix them: the correct distance can be recalculated from the grid position
    df.loc[is_outlier, "distance_km"] = grid_distance_km(
        df.loc[is_outlier, "location_x"], df.loc[is_outlier, "location_y"])

    # Encoding
    df["road_condition"] = df["road_condition"].map(ROAD_MAP)
    df["weather"] = df["weather"].map(WEATHER_MAP)
    df["risk_level"] = df["risk_level"].astype(str).map(RISK_MAP).astype(int)
    df = pd.get_dummies(df, columns=["emergency_type", "time_of_day"], dtype=int)

    return df[FEATURE_COLUMNS + TARGET_COLUMNS]


def make_preprocessing_graphs(df_raw, df_clean):
    plt.figure(figsize=(5, 4))
    plt.boxplot(df_raw["distance_km"])
    plt.title("Distance before outlier handling")
    plt.ylabel("km")
    plt.savefig(_path(GRAPH_FOLDER, "distance_before.png"))
    plt.close()

    plt.figure(figsize=(5, 4))
    plt.boxplot(df_clean["distance_km"])
    plt.title("Distance after outlier handling")
    plt.ylabel("km")
    plt.savefig(_path(GRAPH_FOLDER, "distance_after.png"))
    plt.close()


# ----------------------------------------------------------------------
# 3. Split first, then scale using the TRAIN part only
# ----------------------------------------------------------------------
def split_data(df_clean, test_size=0.2, seed=42):
    train_df, test_df = train_test_split(
        df_clean, test_size=test_size, random_state=seed, stratify=df_clean["risk_level"])
    return train_df, test_df


def load_split():
    """For Module 3: returns (train_df, test_df). Cleaned and encoded, NOT scaled.
    Fit your own scaler on the train part only. KNN used exactly this split."""
    train_df = pd.read_csv(_path(BASE_DIR, "train_clean.csv"))
    test_df = pd.read_csv(_path(BASE_DIR, "test_clean.csv"))
    return train_df, test_df


def _scale(scaler, X):
    """Scales X and keeps it as a table with column names."""
    return pd.DataFrame(scaler.transform(X[FEATURE_COLUMNS]), columns=FEATURE_COLUMNS, index=X.index)


# ----------------------------------------------------------------------
# 4a. KNN classifier (risk)
# ----------------------------------------------------------------------
def train_risk_model(train_df, test_df, scaler):
    X_train, y_train = _scale(scaler, train_df), train_df["risk_level"]
    X_test, y_test = _scale(scaler, test_df), test_df["risk_level"]

    # Choose k with 5-fold cross-validation on the TRAIN part only
    pipe = Pipeline([("scale", StandardScaler()), ("knn", KNeighborsClassifier())])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(pipe, {"knn__n_neighbors": K_VALUES}, cv=cv,
                        scoring="accuracy", return_train_score=True)
    grid.fit(train_df[FEATURE_COLUMNS], y_train)

    results_df = pd.DataFrame({
        "k": K_VALUES,
        "train_accuracy": grid.cv_results_["mean_train_score"].round(3),
        "cv_accuracy": grid.cv_results_["mean_test_score"].round(3),
        "cv_std": grid.cv_results_["std_test_score"].round(3),
    })
    best_k = int(grid.best_params_["knn__n_neighbors"])

    plt.figure()
    plt.plot(results_df["k"], results_df["train_accuracy"], marker="o", label="Train")
    plt.plot(results_df["k"], results_df["cv_accuracy"], marker="o", label="Cross-validation")
    plt.xlabel("k (number of neighbors)")
    plt.ylabel("Accuracy")
    plt.title("KNN risk classifier: accuracy for different k")
    plt.legend()
    plt.savefig(_path(GRAPH_FOLDER, "knn_risk_k_comparison.png"))
    plt.close()

    # Final model, then the test set is used ONE time
    model = KNeighborsClassifier(n_neighbors=best_k)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    proba = model.predict_proba(X_test)

    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
    test_metrics = {
        "best_k": best_k,
        "accuracy": round(accuracy_score(y_test, y_pred), 3),
        "macro_precision": round(prec, 3),
        "macro_recall": round(rec, 3),
        "macro_f1": round(f1, 3),
        "roc_auc_macro_ovr": round(roc_auc_score(y_test, proba, multi_class="ovr", average="macro"), 3),
    }

    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["Low", "Medium", "High"]).plot(cmap="Blues")
    plt.title("KNN risk classifier: confusion matrix (test set)")
    plt.savefig(_path(GRAPH_FOLDER, "knn_risk_confusion_matrix.png"))
    plt.close()

    print("Best k for risk (cross-validation):", best_k)
    print(cm)
    print(classification_report(y_test, y_pred, target_names=["Low", "Medium", "High"]))
    return model, results_df, test_metrics


# ----------------------------------------------------------------------
# 4b. KNN regressor (response time)
# ----------------------------------------------------------------------
def train_time_model(train_df, test_df, scaler):
    X_train, y_train = _scale(scaler, train_df), train_df["response_time"]
    X_test, y_test = _scale(scaler, test_df), test_df["response_time"]

    pipe = Pipeline([("scale", StandardScaler()), ("knn", KNeighborsRegressor())])
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(
        pipe, {"knn__n_neighbors": K_VALUES}, cv=cv, refit="mae", return_train_score=True,
        scoring={"mae": "neg_mean_absolute_error", "mse": "neg_mean_squared_error", "r2": "r2"})
    grid.fit(train_df[FEATURE_COLUMNS], y_train)

    results_df = pd.DataFrame({
        "k": K_VALUES,
        "train_MAE": np.abs(grid.cv_results_["mean_train_mae"]).round(2),
        "cv_MAE": (-grid.cv_results_["mean_test_mae"]).round(2),
        "cv_MSE": (-grid.cv_results_["mean_test_mse"]).round(2),
        "cv_R2": grid.cv_results_["mean_test_r2"].round(3),
    })
    best_k = int(grid.best_params_["knn__n_neighbors"])

    plt.figure()
    plt.plot(results_df["k"], results_df["train_MAE"], marker="o", label="Train")
    plt.plot(results_df["k"], results_df["cv_MAE"], marker="o", label="Cross-validation")
    plt.xlabel("k (number of neighbors)")
    plt.ylabel("MAE (minutes)")
    plt.title("KNN time predictor: error for different k")
    plt.legend()
    plt.savefig(_path(GRAPH_FOLDER, "knn_time_k_comparison.png"))
    plt.close()

    model = KNeighborsRegressor(n_neighbors=best_k)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    plt.figure()
    plt.scatter(y_test, y_pred)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="red")
    plt.xlabel("Actual response time (min)")
    plt.ylabel("Predicted response time (min)")
    plt.title("KNN regressor: actual vs predicted (test set)")
    plt.savefig(_path(GRAPH_FOLDER, "knn_time_actual_vs_predicted.png"))
    plt.close()

    test_metrics = {
        "best_k": best_k,
        "MAE": round(mean_absolute_error(y_test, y_pred), 2),
        "MSE": round(mean_squared_error(y_test, y_pred), 2),
        "R2": round(r2_score(y_test, y_pred), 3),
    }
    print("Best k for time (cross-validation):", best_k)
    print("Test MAE:", test_metrics["MAE"], " R2:", test_metrics["R2"])
    return model, results_df, test_metrics


# ----------------------------------------------------------------------
# 5. K-Means: group similar locations
# ----------------------------------------------------------------------
def run_kmeans(full_df, scaler, n_clusters=3):
    """Groups locations. Clusters are numbered by average risk:
    0 = lowest risk area, 2 = highest risk area."""
    X = _scale(scaler, full_df)[CLUSTER_COLUMNS].values

    rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        rows.append({"k": k, "inertia": round(km.inertia_, 1),
                     "silhouette": round(silhouette_score(X, labels), 3)})
    k_table = pd.DataFrame(rows)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(k_table["k"], k_table["inertia"], marker="o")
    ax[0].set_title("Elbow method (lower is tighter)")
    ax[0].set_xlabel("k")
    ax[0].set_ylabel("Inertia")
    ax[1].plot(k_table["k"], k_table["silhouette"], marker="o")
    ax[1].set_title("Silhouette score (higher is better)")
    ax[1].set_xlabel("k")
    ax[1].set_ylabel("Silhouette")
    plt.savefig(_path(GRAPH_FOLDER, "kmeans_elbow_silhouette.png"))
    plt.close()

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    raw_labels = kmeans.fit_predict(X)

    # Renumber clusters so that 0 = lowest average risk ... 2 = highest
    risk_by_cluster = full_df.groupby(raw_labels)["risk_level"].mean()
    order = list(risk_by_cluster.sort_values().index)          # old numbers, lowest risk first
    kmeans.cluster_centers_ = kmeans.cluster_centers_[order]
    labels = kmeans.predict(X)

    df_out = full_df.copy()
    df_out["cluster"] = labels
    summary = df_out.groupby("cluster")[CLUSTER_COLUMNS + ["distance_km", "weather",
                                                          "risk_level", "response_time"]].mean().round(2)
    summary["count"] = df_out["cluster"].value_counts().sort_index()
    summary["name"] = [CLUSTER_NAMES[i] for i in summary.index]

    pca = PCA(n_components=2)
    X2 = pca.fit_transform(X)
    centers2 = pca.transform(kmeans.cluster_centers_)
    plt.figure(figsize=(7, 5))
    plt.scatter(X2[:, 0], X2[:, 1], c=labels, cmap="viridis", alpha=0.7)
    plt.scatter(centers2[:, 0], centers2[:, 1], c="red", marker="X", s=200, label="Cluster centers")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.title("K-Means clusters (k=3), 0 = low risk, 2 = high risk")
    plt.legend()
    plt.savefig(_path(GRAPH_FOLDER, "kmeans_clusters.png"))
    plt.close()

    # Map of the grid: which cluster each emergency location belongs to
    plt.figure(figsize=(6, 5))
    plt.scatter(df_out["location_x"] + np.random.RandomState(0).uniform(-0.25, 0.25, len(df_out)),
                df_out["location_y"] + np.random.RandomState(1).uniform(-0.25, 0.25, len(df_out)),
                c=labels, cmap="viridis", alpha=0.8)
    plt.xlabel("location_x")
    plt.ylabel("location_y")
    plt.title("Clusters on the 10 x 10 grid")
    plt.savefig(_path(GRAPH_FOLDER, "kmeans_grid_map.png"))
    plt.close()

    print(k_table)
    print(summary.to_string())
    return kmeans, df_out, k_table, summary


# ----------------------------------------------------------------------
# 6. For Module 4: predictions
# ----------------------------------------------------------------------
_models = {}


def _load_models():
    if not _models:
        _models["scaler"] = joblib.load(_path(BASE_DIR, "scaler.pkl"))
        _models["risk"] = joblib.load(_path(BASE_DIR, "knn_risk.pkl"))
        _models["time"] = joblib.load(_path(BASE_DIR, "knn_time.pkl"))
        _models["kmeans"] = joblib.load(_path(BASE_DIR, "kmeans.pkl"))
    return _models


def _check_choice(name, value, allowed):
    if value not in allowed:
        raise ValueError(f"{name} must be one of {list(allowed)}, got {value!r}")


def _records_to_features(records, station=STATION):
    """Turns a list of record dictionaries into the 14-column feature table."""
    rows = []
    for r in records:
        _check_choice("weather", r["weather"], WEATHER_MAP)
        _check_choice("road_condition", r["road_condition"], ROAD_MAP)
        _check_choice("emergency_type", r["emergency_type"], EMERGENCY_TYPES)
        _check_choice("time_of_day", r["time_of_day"], TIMES_OF_DAY)
        if not (0 <= r["location_x"] < GRID_SIZE and 0 <= r["location_y"] < GRID_SIZE):
            raise ValueError(f"location must be inside the {GRID_SIZE}x{GRID_SIZE} grid (0 to {GRID_SIZE - 1})")
        if not (1 <= r["traffic_level"] <= 10):
            raise ValueError("traffic_level must be between 1 and 10")

        row = {col: 0 for col in FEATURE_COLUMNS}
        row["location_x"] = r["location_x"]
        row["location_y"] = r["location_y"]
        row["distance_km"] = r.get("distance_km",
                                   float(grid_distance_km(r["location_x"], r["location_y"], station)))
        row["traffic_level"] = r["traffic_level"]
        row["weather"] = WEATHER_MAP[r["weather"]]
        row["road_condition"] = ROAD_MAP[r["road_condition"]]
        row["emergency_type_" + r["emergency_type"]] = 1
        row["time_of_day_" + r["time_of_day"]] = 1
        rows.append(row)
    return pd.DataFrame(rows)[FEATURE_COLUMNS]


def _predict_features(X_new):
    models = _load_models()
    X_scaled = _scale(models["scaler"], X_new)
    risk_code = models["risk"].predict(X_scaled).astype(int)
    proba = models["risk"].predict_proba(X_scaled)
    classes = list(models["risk"].classes_)
    # expected risk from 0 (Low) to 2 (High): smooth number, good for route costs
    risk_score = proba @ np.array(classes, dtype=float)
    time_min = models["time"].predict(X_scaled)
    cluster = models["kmeans"].predict(X_scaled[CLUSTER_COLUMNS].values)
    return risk_code, proba, classes, risk_score, time_min, cluster


def predict_new(record, station=STATION):
    """
    Predict for ONE emergency. record is a dictionary:
      {"location_x": 3, "location_y": 7, "traffic_level": 8,
       "weather": "Rain", "road_condition": "Poor",
       "emergency_type": "Building Fire", "time_of_day": "Night"}
    distance_km is optional: if missing it is calculated from the location and the station.
    Returns risk, probabilities, risk_score (0 to 2), response time (minutes) and cluster.
    """
    X_new = _records_to_features([record], station)
    risk_code, proba, classes, risk_score, time_min, cluster = _predict_features(X_new)
    return {
        "risk_code": int(risk_code[0]),
        "risk_level": RISK_NAMES[int(risk_code[0])],
        "risk_probability": {RISK_NAMES[int(c)]: round(float(p), 2) for c, p in zip(classes, proba[0])},
        "risk_score": round(float(risk_score[0]), 2),
        "response_time_min": round(float(time_min[0]), 1),
        "cluster": int(cluster[0]),
        "cluster_name": CLUSTER_NAMES[int(cluster[0])],
    }


def predict_grid(traffic=5, road="Average", weather="Clear",
                 emergency_type="Building Fire", time_of_day="Morning", station=STATION):
    """
    Predict risk and response time for EVERY cell of the 10 x 10 grid (for route costs).
      traffic : a number 1-10, or a 10x10 array of numbers
      road    : "Good" / "Average" / "Poor", or a 10x10 array of those words
    Arrays are indexed [x][y] (x = location_x, y = location_y).
    Returns a dictionary of 10x10 numpy arrays:
      "risk_code"  (0 Low, 1 Medium, 2 High)
      "risk_score" (0.0 to 2.0, smooth risk for use as a route cost)
      "response_time_min"
      "cluster"    (0 low-risk area ... 2 high-risk area)
    """
    shape = (GRID_SIZE, GRID_SIZE)
    traffic_grid = np.broadcast_to(np.asarray(traffic), shape)
    road_grid = np.broadcast_to(np.asarray(road, dtype=object), shape)

    records = []
    for x in range(GRID_SIZE):
        for y in range(GRID_SIZE):
            records.append({
                "location_x": x, "location_y": y,
                "traffic_level": float(traffic_grid[x, y]), "road_condition": str(road_grid[x, y]),
                "weather": weather, "emergency_type": emergency_type, "time_of_day": time_of_day,
            })
    X_new = _records_to_features(records, station)
    risk_code, _, _, risk_score, time_min, cluster = _predict_features(X_new)
    return {
        "risk_code": risk_code.reshape(shape),
        "risk_score": np.round(risk_score.reshape(shape), 3),
        "response_time_min": np.round(time_min.reshape(shape), 1),
        "cluster": cluster.reshape(shape),
    }


# ----------------------------------------------------------------------
# Build everything
# ----------------------------------------------------------------------
def main():
    os.makedirs(GRAPH_FOLDER, exist_ok=True)
    os.makedirs(RESULTS_FOLDER, exist_ok=True)

    # 1-2. Data
    df_raw = generate_dataset()
    df_raw.to_csv(_path(BASE_DIR, "dataset.csv"), index=False)
    print("Dataset shape:", df_raw.shape)
    print("Missing values before cleaning:")
    print(df_raw.isna().sum())

    df_clean = clean_data(df_raw)
    make_preprocessing_graphs(df_raw, df_clean)
    df_clean.to_csv(_path(BASE_DIR, "dataset_clean.csv"), index=False)
    print("Missing values after cleaning:", int(df_clean.isna().sum().sum()))

    # 3. Split first, scaler learns from the train part only
    train_df, test_df = split_data(df_clean)
    train_df.to_csv(_path(BASE_DIR, "train_clean.csv"), index=False)
    test_df.to_csv(_path(BASE_DIR, "test_clean.csv"), index=False)
    print("Train rows:", len(train_df), " Test rows:", len(test_df))

    scaler = StandardScaler().fit(train_df[FEATURE_COLUMNS])
    joblib.dump(scaler, _path(BASE_DIR, "scaler.pkl"))

    # 4. KNN models
    risk_model, risk_results, risk_test = train_risk_model(train_df, test_df, scaler)
    print(risk_results)
    joblib.dump(risk_model, _path(BASE_DIR, "knn_risk.pkl"))
    risk_results.to_csv(_path(RESULTS_FOLDER, "risk_k_comparison.csv"), index=False)

    time_model, time_results, time_test = train_time_model(train_df, test_df, scaler)
    print(time_results)
    joblib.dump(time_model, _path(BASE_DIR, "knn_time.pkl"))
    time_results.to_csv(_path(RESULTS_FOLDER, "response_time_k_comparison.csv"), index=False)

    pd.DataFrame([{"model": "KNN risk classifier", **risk_test},
                  {"model": "KNN time regressor", **time_test}]).to_csv(
        _path(RESULTS_FOLDER, "knn_test_results.csv"), index=False)

    # 5. K-Means
    kmeans, df_clustered, k_table, summary = run_kmeans(df_clean, scaler)
    joblib.dump(kmeans, _path(BASE_DIR, "kmeans.pkl"))
    df_clustered.to_csv(_path(BASE_DIR, "dataset_clustered.csv"), index=False)
    k_table.to_csv(_path(RESULTS_FOLDER, "kmeans_evaluation.csv"), index=False)
    summary.to_csv(_path(RESULTS_FOLDER, "cluster_summary.csv"))

    # 6. Demo
    print("\nFinal TEST results (test set used once):")
    print("Risk :", risk_test)
    print("Time :", time_test)
    print("\nDemo: one emergency")
    print(predict_new({"location_x": 8, "location_y": 8, "traffic_level": 8,
                       "weather": "Rain", "road_condition": "Poor",
                       "emergency_type": "Building Fire", "time_of_day": "Night"}))
    grid = predict_grid(traffic=5, road="Average", weather="Clear")
    print("Demo: risk_score grid, top-left corner:")
    print(grid["risk_score"][:3, :3])


if __name__ == "__main__":
    main()
