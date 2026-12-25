"""
Assessment M16-A1 | Section B - Task 2
Flask REST API serving delivery_model.joblib at POST /predict.

Run server:
  python section_b_task2_flask_api.py

Test valid request (HTTP 200):
  curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d "{\"distance_km\": 4.5, \"num_items\": 3, \"rain_flag\": 1}"

Test incomplete payload (HTTP 400):
  curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d "{\"distance_km\": 4.5}"
"""

import os
import joblib
import pandas as pd
from flask import Flask, jsonify, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "delivery_model.joblib")
REQUIRED_FIELDS = ("distance_km", "num_items", "rain_flag")

# Load delivery_model.joblib ONCE at application startup (not inside the route handler)
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"'{MODEL_PATH}' not found. Run section_b_task1_save_load_model.py first to create it."
    )

DELIVERY_MODEL = joblib.load(MODEL_PATH)
print(f"[Startup] Loaded delivery model once into memory from: {MODEL_PATH}")

app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": DELIVERY_MODEL is not None}), 200


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({
            "error": "Invalid or missing JSON body.",
            "required_fields": list(REQUIRED_FIELDS),
        }), 400

    missing = [field for field in REQUIRED_FIELDS if field not in payload or payload[field] is None]
    if missing:
        return jsonify({
            "error": f"Missing required field(s): {', '.join(missing)}.",
            "missing_fields": missing,
            "required_fields": list(REQUIRED_FIELDS),
        }), 400

    try:
        distance_km = float(payload["distance_km"])
        num_items = int(payload["num_items"])
        rain_flag = int(payload["rain_flag"])
    except (TypeError, ValueError) as exc:
        return jsonify({
            "error": f"Invalid field data type: {exc}",
            "expected_types": {"distance_km": "float", "num_items": "int", "rain_flag": "0 or 1"},
        }), 400

    if distance_km < 0 or num_items <= 0 or rain_flag not in (0, 1):
        return jsonify({
            "error": "Values out of range: distance_km >= 0, num_items >= 1, rain_flag must be 0 or 1.",
        }), 400

    features_df = pd.DataFrame([{
        "distance_km": distance_km,
        "num_items": num_items,
        "rain_flag": rain_flag,
    }])
    predicted_minutes = round(float(DELIVERY_MODEL.predict(features_df)[0]), 1)

    return jsonify({
        "predicted_delivery_time_min": predicted_minutes,
        "inputs": {
            "distance_km": distance_km,
            "num_items": num_items,
            "rain_flag": rain_flag,
        },
    }), 200


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
