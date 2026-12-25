"""
Helper script to test Section B Task 2 Flask API (POST /predict):
  1. Valid payload -> HTTP 200
  2. Incomplete payload -> HTTP 400
Run after starting: python section_b_task2_flask_api.py
"""

import json
import urllib.error
import urllib.request

URL = "http://127.0.0.1:5000/predict"


def send_post(label: str, payload: dict) -> None:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"}, method="POST")
    print(f"\n--- {label} ---")
    print("Request Payload:", payload)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            print(f"HTTP Status: {resp.status}")
            print("Response Body:", resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        print(f"HTTP Status: {err.code}")
        print("Response Body:", err.read().decode("utf-8"))


if __name__ == "__main__":
    send_post("Valid Request (Expected HTTP 200)", {"distance_km": 4.5, "num_items": 3, "rain_flag": 1})
    send_post("Incomplete Payload (Expected HTTP 400)", {"distance_km": 4.5})
