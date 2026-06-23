from flask import Flask, jsonify, render_template, request
import joblib
import json
import pandas as pd
from pathlib import Path

app = Flask(__name__, template_folder="templates")

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "loan_model.pkl"
FEATURES_PATH = ROOT / "models" / "feature_columns.json"

model = None
feature_columns = None


def load_artifacts():
    global model, feature_columns
    model = joblib.load(MODEL_PATH)
    with open(FEATURES_PATH, "r", encoding="utf8") as fh:
        feature_columns = json.load(fh)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    # Accept JSON or form data
    data = request.get_json(silent=True)
    if data is None:
        data = request.form.to_dict()

    # Ensure feature order matches training
    input_df = pd.DataFrame([data])
    # Cast columns to the training set columns, missing cols filled with NaN
    input_df = input_df.reindex(columns=feature_columns)

    # Convert numeric columns when possible
    for col in input_df.columns:
        try:
            input_df[col] = pd.to_numeric(input_df[col])
        except Exception:
            pass

    pred = model.predict(input_df)
    result = "Approved" if int(pred[0]) == 1 else "Rejected"
    return jsonify({"prediction": result})


if __name__ == '__main__':
    load_artifacts()
    app.run(host='0.0.0.0', port=5000, debug=True)