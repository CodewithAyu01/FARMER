# Crop Recommendation App

This workspace contains two main components:

* `front.py` – a command-line script that trains a crop recommendation model (using
  either a provided ZIP of data or a synthetic dataset) and makes predictions.
* `Back.py` – a Streamlit web front‑end that wraps the same logic for an interactive
  browser interface.
* `app.py` – helper module exposing shared functions (`train_crop_model`,
  `soil_map`, `season_map`, `predict_top_crops`).

## Setup

Make sure you have a Python 3.8+ environment activated. Then install the
dependencies:

```bash
pip install -r requirements.txt
```

Alternatively you can install individual packages:

```bash
pip install pandas numpy scikit-learn joblib streamlit gtts
```

## Running the CLI

```bash
python front.py
```

By default the script trains with a fixed random forest (200 trees). To
experiment with model hyperparameters and potentially improve accuracy, you
can call the underlying function with `tune=True` from a Python shell:

```python
import front
front.train_crop_model("path/to/data.zip", tune=True)
```

This runs a small grid search over `n_estimators` and `max_depth` and prints
the best parameters.

If the ZIP file referred to in the script does not exist a small synthetic dataset
is generated automatically and the model is trained from that. The script will
print training accuracy and a few example crop recommendations.

To use your own data supply a path to a ZIP file containing a CSV. The CSV
should have the usual features (`N`, `P`, `K`, `temperature`, `humidity`,
`ph`, `rainfall`) and a target column named `label` or `crop`.  A `Season` column
is optional.

## Running the Streamlit app

```bash
python -m streamlit run Back.py
```

The app uses the same training/prediction code; once the model is ready you can
select soil type, season and number of recommendations, and the results will
be spoken in Hindi using the `gtts` text‑to‑speech engine.

## Notes

* All prints in the code avoid emojis and Hindi characters (except inside
  Streamlit UI) to prevent encoding errors on Windows consoles (cp1252).
* `app.py` exists solely to allow both `front.py` and `Back.py` to import a
  common API without circular behaviour.
* If you edit `front.py` the CLI behaviour is automatically available via
  `app.main` as well.

---

Feel free to modify the maps, dataset path or training parameters as needed.
