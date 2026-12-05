# ============================================================
# Project: FireGuard AI - Smart Fire and Rescue Routing System
# Module 3: Neural Networks and Evaluation
# Student Name: Umaima Ahmed
# Roll Number: 2258404
# Course: Artificial Intelligence Lab
#
# What this file does:
#   1. train_all() builds two Keras risk networks and one response-time network,
#      compares them with the KNN models from Module 2, and saves everything.
#      Run it with:  python neural_network.py
#   2. predict_emergency() and predict_grid() use the SAVED models, so other
#      modules (Module 4) can import them without any training:
#          from neural_network import predict_emergency, predict_grid
# ============================================================

import os
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # folder where this file lives

FEATURE_COLUMNS = [
    "location_x", "location_y", "distance_km", "traffic_level", "weather", "road_condition",
    "emergency_type_Building Fire", "emergency_type_Gas Leak",
    "emergency_type_Rescue", "emergency_type_Vehicle Fire",
    "time_of_day_Afternoon", "time_of_day_Evening",
    "time_of_day_Morning", "time_of_day_Night",
]
RISK_NAMES = {0: "Low", 1: "Medium", 2: "High"}

_models = {}


def _load_models():
    """Loads the saved scaler and the saved Keras models (only the first time)."""
    if not _models:
        from tensorflow import keras
        _models["scaler"] = joblib.load(os.path.join(BASE_DIR, "models", "scaler.pkl"))
        _models["risk"] = keras.models.load_model(os.path.join(BASE_DIR, "models", "best_risk_model.keras"))
        _models["time"] = keras.models.load_model(os.path.join(BASE_DIR, "models", "response_time_model.keras"))
    return _models


def _predict_features(X_new):
    """X_new: table with the 14 FEATURE_COLUMNS. Returns risk probabilities and response times."""
    models = _load_models()
    X_scaled = models["scaler"].transform(X_new[FEATURE_COLUMNS])
    probabilities = models["risk"].predict(X_scaled, verbose=0)
    times = models["time"].predict(X_scaled, verbose=0).flatten()
    return probabilities, times


def predict_emergency(new_record):
    """
    Predicts the risk (with probabilities) and the response time of ONE emergency.

    new_record can be the SAME dictionary that data_ml.predict_new() takes:
        {"location_x": 8, "location_y": 8, "traffic_level": 8, "weather": "Rain",
         "road_condition": "Poor", "emergency_type": "Building Fire", "time_of_day": "Night"}
    or a dictionary with the 14 already-encoded FEATURE_COLUMNS.
    """
    if "emergency_type" in new_record:
        from data_ml import _records_to_features        # turns words into the 14 columns
        X_new = _records_to_features([new_record])
    else:
        X_new = pd.DataFrame([new_record], columns=FEATURE_COLUMNS)

    probabilities, times = _predict_features(X_new)
    p = probabilities[0]
    code = int(p.argmax())
    names_probs = {"Low": float(p[0]), "Medium": float(p[1]), "High": float(p[2])}
    return {
        # same keys as data_ml.predict_new()
        "risk_code": code,
        "risk_level": RISK_NAMES[code],
        "risk_probability": {k: round(v, 2) for k, v in names_probs.items()},
        "risk_score": round(float(p[1] + 2 * p[2]), 2),        # 0 (Low) to 2 (High)
        "response_time_min": round(float(times[0]), 1),
        # original key names, kept for the report
        "predicted_risk": RISK_NAMES[code],
        "risk_probabilities": names_probs,
        "predicted_response_time": float(times[0]),
    }


def predict_grid(traffic=5, road="Average", weather="Clear",
                 emergency_type="Building Fire", time_of_day="Morning", station=(0, 0)):
    """
    Same idea and inputs as data_ml.predict_grid(), but using the neural networks.
    Returns 10 x 10 arrays indexed [x][y]: "risk_code", "risk_score", "response_time_min".
    """
    from data_ml import _records_to_features, GRID_SIZE
    shape = (GRID_SIZE, GRID_SIZE)
    traffic_grid = np.broadcast_to(np.asarray(traffic), shape)
    road_grid = np.broadcast_to(np.asarray(road, dtype=object), shape)

    records = []
    for x in range(GRID_SIZE):
        for y in range(GRID_SIZE):
            records.append({"location_x": x, "location_y": y,
                            "traffic_level": float(traffic_grid[x, y]), "road_condition": str(road_grid[x, y]),
                            "weather": weather, "emergency_type": emergency_type, "time_of_day": time_of_day})
    probabilities, times = _predict_features(_records_to_features(records, station))
    return {
        "risk_code": probabilities.argmax(axis=1).reshape(shape),
        "risk_score": np.round(probabilities[:, 1] + 2 * probabilities[:, 2], 3).reshape(shape),
        "response_time_min": np.round(times, 1).reshape(shape),
    }


def train_all():
    """Trains, compares and saves everything (the full Module 3 work)."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    np.random.seed(42)
    tf.random.set_seed(42)
    random.seed(42)

    print("==============================================")
    print("       FIREGUARD AI - MODULE 3")
    print("   Neural Networks and Evaluation")
    print("==============================================")
    print("TensorFlow Version:", tf.__version__)

    for folder in ("dataset", "models", "results"):
        os.makedirs(os.path.join(BASE_DIR, folder), exist_ok=True)

    import pandas as pd

    # Load Module 2 training and testing datasets
    train_df = pd.read_csv(os.path.join(BASE_DIR, "dataset", "train_clean.csv"))
    test_df = pd.read_csv(os.path.join(BASE_DIR, "dataset", "test_clean.csv"))

    # Display dataset information
    print("Training Dataset Shape:", train_df.shape)
    print("Testing Dataset Shape:", test_df.shape)

    print("\nTraining Dataset Preview:")
    print(train_df.head())

    print("\nTesting Dataset Preview:")
    print(test_df.head())

    # Display all column names
    print("Training Columns:")
    print(train_df.columns.tolist())

    print("\nTesting Columns:")
    print(test_df.columns.tolist())

    # Define the 14 input features
    FEATURE_COLUMNS = [
        "location_x",
        "location_y",
        "distance_km",
        "traffic_level",
        "weather",
        "road_condition",
        "emergency_type_Building Fire",
        "emergency_type_Gas Leak",
        "emergency_type_Rescue",
        "emergency_type_Vehicle Fire",
        "time_of_day_Afternoon",
        "time_of_day_Evening",
        "time_of_day_Morning",
        "time_of_day_Night"
    ]

    # Separate training inputs and targets
    X_train = train_df[FEATURE_COLUMNS]
    y_train_risk = train_df["risk_level"]
    y_train_time = train_df["response_time"]

    # Separate testing inputs and targets
    X_test = test_df[FEATURE_COLUMNS]
    y_test_risk = test_df["risk_level"]
    y_test_time = test_df["response_time"]

    # Display shapes
    print("Training Input Shape:", X_train.shape)
    print("Testing Input Shape:", X_test.shape)

    print("\nRisk Training Shape:", y_train_risk.shape)
    print("Response Time Training Shape:", y_train_time.shape)

    print("\nData separation completed successfully!")

    import joblib

    # Load the scaler saved by Module 2
    scaler = joblib.load(os.path.join(BASE_DIR, "models", "scaler.pkl"))

    # Load Module 2 KNN models
    knn_risk = joblib.load(os.path.join(BASE_DIR, "models", "knn_risk.pkl"))
    knn_time = joblib.load(os.path.join(BASE_DIR, "models", "knn_time.pkl"))

    # Scale training and testing inputs
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Display results
    print("Training Data Shape:", X_train_scaled.shape)
    print("Testing Data Shape:", X_test_scaled.shape)

    print("\nFirst 5 scaled training records:")
    print(X_train_scaled[:5])

    print("\nFeature scaling completed successfully!")
    print("KNN models loaded successfully!")

    # Count each risk category in training data
    print("Training Risk Distribution:")
    print(y_train_risk.value_counts().sort_index())

    print("\nTesting Risk Distribution:")
    print(y_test_risk.value_counts().sort_index())

    # Risk category names
    print("\nRisk Labels:")
    print("0 = Low Risk")
    print("1 = Medium Risk")
    print("2 = High Risk")

    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Input

    # Set random seed for reproducible results
    tf.random.set_seed(42)

    # Build Neural Network Architecture 1
    model_1 = Sequential([
        Input(shape=(14,)),
        Dense(64, activation="relu"),
        Dense(32, activation="relu"),
        Dense(3, activation="softmax")
    ])

    # Compile the model
    model_1.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # Display model structure
    model_1.summary()

    from tensorflow.keras.callbacks import EarlyStopping

    # Stop training if validation loss does not improve
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

    # Train Neural Network Architecture 1
    history_1 = model_1.fit(
        X_train_scaled,
        y_train_risk,
        epochs=50,
        batch_size=16,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=1
    )

    print("\nArchitecture 1 training completed!")

    import matplotlib.pyplot as plt

    # Plot training and validation accuracy
    plt.figure(figsize=(8, 5))

    plt.plot(history_1.history["accuracy"], label="Training Accuracy")
    plt.plot(history_1.history["val_accuracy"], label="Validation Accuracy")

    plt.title("Architecture 1 - Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.savefig(os.path.join(BASE_DIR, "results", "architecture1_accuracy.png"))
    plt.close()


    # Plot training and validation loss
    plt.figure(figsize=(8, 5))

    plt.plot(history_1.history["loss"], label="Training Loss")
    plt.plot(history_1.history["val_loss"], label="Validation Loss")

    plt.title("Architecture 1 - Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.savefig(os.path.join(BASE_DIR, "results", "architecture1_loss.png"))
    plt.close()

    print("Architecture 1 graphs saved successfully!")

    # Retrain Architecture 2 with increased patience

    tf.random.set_seed(42)

    # Create a new copy of Architecture 2
    model_2 = Sequential([
        Input(shape=(14,)),
        Dense(128, activation="relu"),
        Dense(64, activation="relu"),
        Dense(32, activation="relu"),
        Dense(3, activation="softmax")
    ])

    model_2.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # Increase patience to allow more training
    early_stop_2 = EarlyStopping(
        monitor="val_loss",
        patience=20,
        restore_best_weights=True
    )

    history_2 = model_2.fit(
        X_train_scaled,
        y_train_risk,
        epochs=50,
        batch_size=16,
        validation_split=0.2,
        callbacks=[early_stop_2],
        verbose=1
    )

    print("\nArchitecture 2 retraining completed!")
    print("Total epochs trained:", len(history_2.history["loss"]))

    # Updated Architecture 2 graphs after retraining

    import matplotlib.pyplot as plt

    # Accuracy graph
    plt.figure(figsize=(8, 5))
    plt.plot(history_2.history["accuracy"], label="Training Accuracy")
    plt.plot(history_2.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Architecture 2 - Updated Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(BASE_DIR, "results", "architecture2_accuracy.png"))
    plt.close()

    # Loss graph
    plt.figure(figsize=(8, 5))
    plt.plot(history_2.history["loss"], label="Training Loss")
    plt.plot(history_2.history["val_loss"], label="Validation Loss")
    plt.title("Architecture 2 - Updated Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(BASE_DIR, "results", "architecture2_loss.png"))
    plt.close()

    print("Updated Architecture 2 graphs saved successfully!")

    # Update predictions after Architecture 2 retraining

    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

    # Architecture 1 predictions
    probabilities_1 = model_1.predict(X_test_scaled)
    predictions_1 = probabilities_1.argmax(axis=1)

    # Updated Architecture 2 predictions
    probabilities_2 = model_2.predict(X_test_scaled)
    predictions_2 = probabilities_2.argmax(axis=1)

    # KNN predictions
    knn_predictions = knn_risk.predict(X_test_scaled)

    # Calculate comparison metrics
    final_comparison = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],

        "Architecture 1": [
            accuracy_score(y_test_risk, predictions_1),
            precision_score(y_test_risk, predictions_1, average="macro"),
            recall_score(y_test_risk, predictions_1, average="macro"),
            f1_score(y_test_risk, predictions_1, average="macro"),
            roc_auc_score(y_test_risk, probabilities_1, multi_class="ovr", average="macro")
        ],

        "Architecture 2": [
            accuracy_score(y_test_risk, predictions_2),
            precision_score(y_test_risk, predictions_2, average="macro"),
            recall_score(y_test_risk, predictions_2, average="macro"),
            f1_score(y_test_risk, predictions_2, average="macro"),
            roc_auc_score(y_test_risk, probabilities_2, multi_class="ovr", average="macro")
        ],

        "KNN (Module 2)": [
            accuracy_score(y_test_risk, knn_predictions),
            precision_score(y_test_risk, knn_predictions, average="macro"),
            recall_score(y_test_risk, knn_predictions, average="macro"),
            f1_score(y_test_risk, knn_predictions, average="macro"),
            roc_auc_score(y_test_risk, knn_risk.predict_proba(X_test_scaled), multi_class="ovr", average="macro")
        ]
    })

    # Display and save updated results
    print("UPDATED FINAL MODEL COMPARISON")
    print(final_comparison.round(4))

    final_comparison.to_csv(
        os.path.join(BASE_DIR, "results", "model_comparison.csv"),
        index=False
    )

    print("Updated comparison table saved successfully!")

    # Updated confusion matrices

    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    # Architecture 1
    ConfusionMatrixDisplay.from_predictions(
        y_test_risk, predictions_1,
        display_labels=["Low", "Medium", "High"],
        cmap="Blues"
    )
    plt.title("Architecture 1 - Confusion Matrix")
    plt.savefig(os.path.join(BASE_DIR, "results", "architecture1_confusion_matrix.png"))
    plt.close()

    # Architecture 2
    ConfusionMatrixDisplay.from_predictions(
        y_test_risk, predictions_2,
        display_labels=["Low", "Medium", "High"],
        cmap="Greens"
    )
    plt.title("Architecture 2 - Updated Confusion Matrix")
    plt.savefig(os.path.join(BASE_DIR, "results", "architecture2_confusion_matrix.png"))
    plt.close()

    # KNN
    ConfusionMatrixDisplay.from_predictions(
        y_test_risk, knn_predictions,
        display_labels=["Low", "Medium", "High"],
        cmap="Oranges"
    )
    plt.title("KNN - Confusion Matrix")
    plt.savefig(os.path.join(BASE_DIR, "results", "knn_confusion_matrix.png"))
    plt.close()

    print("Updated confusion matrices saved successfully!")

    # ROC Curves and ROC-AUC for all three models

    import matplotlib.pyplot as plt
    from sklearn.preprocessing import label_binarize
    from sklearn.metrics import roc_curve, auc, roc_auc_score

    # Convert actual risk labels into binary format
    y_test_binary = label_binarize(y_test_risk, classes=[0, 1, 2])

    # Store model probabilities
    model_probabilities = {
        "Architecture 1": probabilities_1,
        "Architecture 2": probabilities_2,
        "KNN (Module 2)": knn_risk.predict_proba(X_test_scaled)
    }

    # Calculate and display ROC-AUC scores
    for model_name, probabilities in model_probabilities.items():

        auc_score = roc_auc_score(
            y_test_risk,
            probabilities,
            multi_class="ovr",
            average="macro"
        )

        print(model_name, "ROC-AUC:", round(auc_score, 4))

        # Draw ROC curves for each risk class
        plt.figure(figsize=(8, 5))

        for i, risk_name in enumerate(["Low", "Medium", "High"]):

            fpr, tpr, thresholds = roc_curve(
                y_test_binary[:, i],
                probabilities[:, i]
            )

            class_auc = auc(fpr, tpr)

            plt.plot(
                fpr,
                tpr,
                label=f"{risk_name} (AUC = {class_auc:.2f})"
            )

        plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

        plt.title(model_name + " - ROC Curve")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend()
        plt.grid(True)

        filename = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        plt.savefig(os.path.join(BASE_DIR, "results", filename + "_roc_curve.png"))

        plt.close()

    print("All ROC curves saved successfully!")

    # Neural Network for Response Time Prediction

    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Input
    from tensorflow.keras.callbacks import EarlyStopping

    tf.random.set_seed(42)

    # Build regression model
    time_model = Sequential([
        Input(shape=(14,)),
        Dense(64, activation="relu"),
        Dense(32, activation="relu"),
        Dense(1)
    ])

    # Compile model
    time_model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"]
    )

    # Early stopping
    time_early_stop = EarlyStopping(
        monitor="val_loss",
        patience=20,
        restore_best_weights=True
    )

    # Train response-time model
    time_history = time_model.fit(
        X_train_scaled,
        y_train_time,
        epochs=50,
        batch_size=16,
        validation_split=0.2,
        callbacks=[time_early_stop],
        verbose=1
    )

    print("\nResponse-time model training completed!")
    print("Total epochs trained:", len(time_history.history["loss"]))

    # Compare Neural Network and KNN for Response Time

    from sklearn.metrics import mean_absolute_error, mean_squared_error

    # Neural Network predictions
    time_predictions_nn = time_model.predict(X_test_scaled).flatten()

    # Load Module 2 KNN regression model
    knn_time = joblib.load(os.path.join(BASE_DIR, "models", "knn_time.pkl"))

    # KNN predictions
    time_predictions_knn = knn_time.predict(X_test_scaled)

    # Calculate MAE and MSE
    nn_mae = mean_absolute_error(y_test_time, time_predictions_nn)
    nn_mse = mean_squared_error(y_test_time, time_predictions_nn)

    knn_mae = mean_absolute_error(y_test_time, time_predictions_knn)
    knn_mse = mean_squared_error(y_test_time, time_predictions_knn)

    # Create comparison table
    time_comparison = pd.DataFrame({
        "Metric": ["MAE", "MSE"],
        "Neural Network": [nn_mae, nn_mse],
        "KNN (Module 2)": [knn_mae, knn_mse]
    })

    print("RESPONSE TIME MODEL COMPARISON")
    print(time_comparison.round(4))

    # Save results
    time_comparison.to_csv(
        os.path.join(BASE_DIR, "results", "response_time_comparison.csv"),
        index=False
    )

    print("Response-time comparison saved successfully!")

    # Save both risk classification models
    model_1.save(os.path.join(BASE_DIR, "models", "architecture1_risk_model.keras"))
    best_risk_model = model_2 if accuracy_score(y_test_risk, predictions_2) >= accuracy_score(y_test_risk, predictions_1) else model_1
    best_risk_model.save(os.path.join(BASE_DIR, "models", "best_risk_model.keras"))

    # Save the response-time prediction model
    time_model.save(os.path.join(BASE_DIR, "models", "response_time_model.keras"))

    # Save the scaler used for preprocessing
    joblib.dump(scaler, os.path.join(BASE_DIR, "models", "scaler.pkl"))

    print("All trained models and scaler saved successfully!")

    import matplotlib.pyplot as plt

    # Plot training and validation loss
    plt.figure(figsize=(8, 5))

    plt.plot(time_history.history["loss"], label="Training Loss")
    plt.plot(time_history.history["val_loss"], label="Validation Loss")

    plt.title("Response Time Model - Training and Validation Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.savefig(os.path.join(BASE_DIR, "results", "response_time_loss.png"))
    plt.close()


    # Plot training and validation MAE
    plt.figure(figsize=(8, 5))

    plt.plot(time_history.history["mae"], label="Training MAE")
    plt.plot(time_history.history["val_mae"], label="Validation MAE")

    plt.title("Response Time Model - Training and Validation MAE")
    plt.xlabel("Epochs")
    plt.ylabel("MAE")
    plt.legend()
    plt.grid(True)

    plt.savefig(os.path.join(BASE_DIR, "results", "response_time_mae.png"))
    plt.close()

    print("Response-time training graphs saved successfully!")

    _models.clear()   # reload the models that were just saved
    # Select one real record from the test dataset
    sample_record = X_test.iloc[0].to_dict()

    # Get predictions for this emergency
    result = predict_emergency(sample_record)

    # Display prediction results
    print("FIREGUARD AI - EMERGENCY PREDICTION")
    print("-----------------------------------")

    print("Predicted Risk:", result["predicted_risk"])

    print("\nRisk Probabilities:")

    for risk, probability in result["risk_probabilities"].items():
        print(risk, ":", round(probability * 100, 2), "%")

    print(
        "\nPredicted Response Time:",
        round(result["predicted_response_time"], 2)
    )


if __name__ == "__main__":
    train_all()
