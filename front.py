"""Utility module for training and using a crop recommendation model.

Provides helpers to load a CSV from a ZIP archive, train a random forest
classifier (with an automatic synthetic‑data fallback), and perform
top‑k crop predictions.  The :mod:`app` package re‑exports the same symbols
for use from the Streamlit front end.
"""

import os
import zipfile

# third-party imports; editor may warn if the environment isn't configured
# properly.  The code will raise an ImportError at runtime if any are missing.
try:
    import pandas as pd  # type: ignore[import]  # noqa: F401
    import numpy as np  # type: ignore[import]  # noqa: F401
    from sklearn.ensemble import RandomForestClassifier  # type: ignore[import]  # noqa: F401
    from sklearn.preprocessing import LabelEncoder  # type: ignore[import]  # noqa: F401
    from sklearn.model_selection import train_test_split  # type: ignore[import]  # noqa: F401
    from sklearn.model_selection import GridSearchCV  # type: ignore[import]  # noqa: F401
    from sklearn.metrics import accuracy_score  # type: ignore[import]  # noqa: F401
    import joblib  # type: ignore[import]  # noqa: F401
except ImportError:
    # missing dependencies will be flagged when running the module
    pass

# Note: spaCy was imported previously but not used anywhere in this module, so
# we remove the dependency to make the code lighter. If you need NLP
# functionality later you can re‑introduce it with a try/except import.

# ---------------- Soil Map (Hindi + English) ----------------
soil_map = {
    "काली मिट्टी (Black Soil)": {
        "N": 80, "P": 45, "K": 50, "ph": 6.5,
        "temperature": 25, "humidity": 60, "rainfall": 200
    },
    "गीली मिट्टी (Wet Soil)": {
        "N": 60, "P": 40, "K": 45, "ph": 6.0,
        "temperature": 22, "humidity": 75, "rainfall": 250
    },
    "लाल मिट्टी (Red Soil)": {
        "N": 40, "P": 30, "K": 35, "ph": 5.8,
        "temperature": 28, "humidity": 55, "rainfall": 180
    },
    "रेतीली मिट्टी (Sandy Soil)": {
        "N": 30, "P": 20, "K": 25, "ph": 6.2,
        "temperature": 30, "humidity": 40, "rainfall": 150
    },
    "दोमट मिट्टी (Loamy Soil)": {
        "N": 70, "P": 40, "K": 40, "ph": 6.8,
        "temperature": 26, "humidity": 65, "rainfall": 220
    },
    "पीली मिट्टी (Yellow Soil)": {
        "N": 35, "P": 25, "K": 30, "ph": 6.0,
        "temperature": 27, "humidity": 50, "rainfall": 160
    },
    "चिकनी मिट्टी (Clay Soil)": {
        "N": 75, "P": 50, "K": 55, "ph": 6.7,
        "temperature": 24, "humidity": 70, "rainfall": 230
    },
    "अल्कलाइन मिट्टी (Alkaline Soil)": {
        "N": 25, "P": 15, "K": 20, "ph": 8.2,
        "temperature": 29, "humidity": 35, "rainfall": 100
    },
    "अम्लीय मिट्टी (Acidic Soil)": {
        "N": 45, "P": 35, "K": 30, "ph": 5.0,
        "temperature": 23, "humidity": 80, "rainfall": 300
    },
    "जलोढ़ मिट्टी (Alluvial Soil)": {
        "N": 65, "P": 40, "K": 45, "ph": 6.4,
        "temperature": 25, "humidity": 68, "rainfall": 210
    },
}

# ---------------- Season Map ----------------
season_map = {
    "रबी (Rabi)": "Rabi",
    "खरीफ (Kharif)": "Kharif",
    "जायद (Zaid)": "Zaid"
}

# ---------------- ZIP Loader ----------------
def load_csv_from_zip(zip_path, extract_to="dataset"):
    """Extract and return the path to the first CSV inside ``zip_path``.

    Parameters
    ----------
    zip_path : str
        Path to the ZIP archive containing dataset CSV(s).
    extract_to : str
        Directory where the contents will be unpacked.

    Raises
    ------
    ValueError
        If the archive contains no CSV files.
    """
    if not os.path.exists(extract_to):
        os.makedirs(extract_to)

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_to)

    csv_files = [f for f in os.listdir(extract_to) if f.endswith(".csv")]
    if not csv_files:
        raise ValueError("No CSV file found in ZIP!")

    return os.path.join(extract_to, csv_files[0])

# ---------------- Train MODEL WITH ACCURACY ----------------
def _create_synthetic_csv(path, num_rows=200):
    """Generate a small synthetic dataset if none is provided."""
    crops = ["wheat", "rice", "maize", "cotton", "sugarcane"]
    data = {
        "N": np.random.randint(10, 100, size=num_rows),
        "P": np.random.randint(10, 100, size=num_rows),
        "K": np.random.randint(10, 100, size=num_rows),
        "temperature": np.random.uniform(10, 40, size=num_rows),
        "humidity": np.random.uniform(20, 90, size=num_rows),
        "ph": np.random.uniform(4, 9, size=num_rows),
        "rainfall": np.random.uniform(50, 300, size=num_rows),
        "label": np.random.choice(crops, size=num_rows)
    }
    df = pd.DataFrame(data)
    df.to_csv(path, index=False)
    return path


# pylint: disable=too-many-statements

def train_crop_model(zip_path, tune=False):
    """Return a trained classifier, encoders, feature list and accuracy.

    Parameters
    ----------
    zip_path : str
        Path to dataset ZIP. If missing we build a small synthetic dataset.

    Returns
    -------
    model : sklearn estimator
    le : sklearn.preprocessing.LabelEncoder for crop labels
    feature_names : list[str]
    le_season : LabelEncoder or None
    acc : float
        Accuracy on held‑out test set.
    """
    # pylint: disable=too-many-locals
    # permit either a ZIP archive or a raw CSV path
    if not os.path.exists(zip_path):
        print(f"Dataset not found at {zip_path}. generating synthetic data.")
        tmp_csv = "synthetic_crop_data.csv"
        _create_synthetic_csv(tmp_csv)
        csv_path = tmp_csv
    else:
        # if the provided path is a CSV file, use it directly instead of
        # trying to unpack it as a ZIP archive
        if zip_path.lower().endswith(".csv"):
            csv_path = zip_path
        else:
            try:
                csv_path = load_csv_from_zip(zip_path)
            except zipfile.BadZipFile:
                # if it's not a valid zip, assume it's a CSV anyway
                csv_path = zip_path

    df = pd.read_csv(csv_path)
    # if dataset is very large, we can optionally subsample for prototyping
    # accuracy generally improves with more data; tune this limit as needed.
    if isinstance(df, pd.DataFrame) and df.shape[0] > 200000:
        df = df.sample(200000, random_state=42)

    # normalise column names used by the model
    rename_map = {
        "Nitrogen": "N", "Phosphorus": "P", "Potassium": "K",
        "Temperature": "temperature", "Humidity": "humidity",
        "PH": "ph", "pH": "ph", "Rainfall": "rainfall"
    }
    df.rename(columns=rename_map, inplace=True)

    le_season = None
    if "Season" in df.columns:
        le_season = LabelEncoder()
        df["Season"] = le_season.fit_transform(df["Season"])

    target_col = "label" if "label" in df.columns else "crop"

    le = LabelEncoder()
    df[target_col] = le.fit_transform(df[target_col])

    features_df = df.drop(target_col, axis=1)
    y = df[target_col]

    # Train–Test Split
    x_train, x_test, y_train, y_test = train_test_split(
        features_df, y, test_size=0.25, random_state=42, shuffle=True
    )

    # if tuning, try a few different estimators and broader parameter grids
    if tune:
        estimators = []
        # always include random forest
        estimators.append(
            ("rf", RandomForestClassifier(random_state=42))
        )
        # try gradient boosting if available
        try:
            from sklearn.ensemble import HistGradientBoostingClassifier
            estimators.append(
                ("hgb", HistGradientBoostingClassifier(random_state=42))
            )
        except ImportError:
            pass

        # parameter grids for each estimator
        grids = {
            "rf": {
                "n_estimators": [100, 200, 400],
                "max_depth": [None, 10, 20],
                "class_weight": [None, "balanced"],
            },
        }
        if any(name == "hgb" for name, _ in estimators):
            grids["hgb"] = {
                "max_iter": [100, 200],
                "max_depth": [None, 10, 20],
            }

        best_model = None
        best_acc = 0.0
        for name, est in estimators:
            param_grid = grids.get(name, {})
            if param_grid:
                search = GridSearchCV(est, param_grid, cv=3, n_jobs=-1)
                search.fit(x_train, y_train)
                score = search.best_score_
                print(f"{name} best params: {search.best_params_} acc={score:.4f}")
                if score > best_acc:
                    best_acc = score
                    best_model = search.best_estimator_
        if best_model is not None:
            model = best_model
            acc = best_acc
        else:
            model = RandomForestClassifier(random_state=42)
            model.fit(x_train, y_train)
            y_pred = model.predict(x_test)
            acc = accuracy_score(y_test, y_pred)
    else:
        model = RandomForestClassifier(n_estimators=200, random_state=42)
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)
        acc = accuracy_score(y_test, y_pred)

    print("\nModel Training Complete")
    print(f"Training Accuracy: {acc * 100:.2f}%")

    # Save model + accuracy
    joblib.dump(model, "crop_predictor_model.pkl")
    joblib.dump(le, "crop_label_encoder.pkl")
    feature_names = list(features_df.columns)
    joblib.dump(feature_names, "feature_names.pkl")
    joblib.dump(acc, "model_accuracy.pkl")

    if le_season:
        joblib.dump(le_season, "season_label_encoder.pkl")

    return model, le, feature_names, le_season, acc

# ---------------- Prediction ----------------
def predict_top_crops(model, le, feature_names, params, top_k=5):
    """Return the top ``top_k`` predicted crops and their confidence scores.

    Parameters
    ----------
    model : classifier with ``predict_proba``
    le : LabelEncoder fitted on crop labels
    feature_names : list of str
    params : dict mapping feature names to values
    top_k : int, optional
        Number of crops to return.
    """
    df_input = pd.DataFrame([
        {col: params.get(col, 0) for col in feature_names}
    ])
    probs = model.predict_proba(df_input)[0]
    probs = probs / probs.sum()

    idx = np.argsort(probs)[::-1][:top_k]

    crops = le.inverse_transform(idx)
    scores = np.round(probs[idx] * 100, 2)

    return list(crops), list(scores)

# ---------------- MAIN FUNCTION ----------------
def main(zip_path, params, top_k=5, tune=False):
    """Utility entry point used by both CLI and imported callers.

    Parameters
    ----------
    zip_path : str
    params : dict
    top_k : int
    tune : bool, optional
        Whether to perform simple hyperparameter tuning. Defaults to False.
    """

    model_exists = os.path.exists("crop_predictor_model.pkl")
    accuracy_exists = os.path.exists("model_accuracy.pkl")

    # -------- LOAD IF ALL FILES EXIST --------
    if model_exists and accuracy_exists:
        model = joblib.load("crop_predictor_model.pkl")
        le = joblib.load("crop_label_encoder.pkl")
        feature_names = joblib.load("feature_names.pkl")
        acc = joblib.load("model_accuracy.pkl")

        print(f"\nLoaded Model Accuracy: {acc * 100:.2f}%")

        _le_season = (
            joblib.load("season_label_encoder.pkl")
            if os.path.exists("season_label_encoder.pkl")
            else None
        )

    # -------- TRAIN IF ANY FILE IS MISSING --------
    else:
        print("Model or Accuracy file missing. Training again...")
        model, le, feature_names, _le_season, acc = train_crop_model(zip_path, tune=tune)
        print(f"Saved Accuracy = {acc * 100:.2f}%")

    # -------- PREDICT --------
    crops, scores = predict_top_crops(model, le, feature_names, params, top_k)

    print("\nTop Recommended Crops:")
    for crop, score in zip(crops, scores):
        print(f"- {crop}: {score}%")

    return crops, scores, acc


# ---------------- RUN ----------------
if __name__ == "__main__":
    # example usage when running the module directly from the command line
    # path to dataset ZIP or CSV; change as needed
    DEFAULT_ZIP_PATH = "D:/farmer/Crop_recommendation.csv"

    example_params = {
        "N": 60,
        "P": 40,
        "K": 45,
        "temperature": 25,
        "humidity": 70,
        "ph": 6.5,
        "rainfall": 200
    }

    main(DEFAULT_ZIP_PATH, example_params, top_k=5)
