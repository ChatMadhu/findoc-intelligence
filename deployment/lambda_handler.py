
"""Authenticated Lambda inference for the FinDoc research prototype."""

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd

from src.predict import predict_raw

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"

metadata = json.loads(
    (MODEL_DIR / "metadata.json").read_text()
)

release = json.loads(
    (MODEL_DIR / "release.json").read_text()
)

model_path = MODEL_DIR / "model.joblib"

checksum = hashlib.sha256(
    model_path.read_bytes()
).hexdigest()

if checksum != metadata["model_sha256"]:
    raise RuntimeError("Model integrity verification failed")

if checksum != release["model_sha256"]:
    raise RuntimeError("Release integrity verification failed")

if release["approval_status"] != "Approved":
    raise RuntimeError("Model version is not approved")

bundle = joblib.load(model_path)

if list(bundle["features"]) != metadata["features"]:
    raise RuntimeError("Model feature mismatch")

if bundle["threshold"] != metadata["threshold"]:
    raise RuntimeError("Model threshold mismatch")


def lambda_handler(event, context):
    """Return research predictions without lending decisions."""

    try:
        if not isinstance(event, dict):
            raise ValueError("Invalid request")

        records = event.get("records")

        if not isinstance(records, list):
            raise ValueError("Invalid records")

        if not 1 <= len(records) <= 100:
            raise ValueError("Invalid batch size")

        if not all(isinstance(r, dict) for r in records):
            raise ValueError("Invalid record format")

        frame = pd.DataFrame(records)

        probabilities = predict_raw(bundle, frame)

        return {
            "statusCode": 200,
            "body": {
                "status": "research_only",
                "registry_version": release["version"],
                "model_version": metadata["model_version"],
                "model_sha256": checksum,
                "predictions": [
                    {
                        "default_probability": float(p)
                    }
                    for p in probabilities
                ]
            }
        }

    except (ValueError, TypeError, KeyError):
        return {
            "statusCode": 400,
            "body": {
                "status": "invalid_input"
            }
        }

    except Exception:
        return {
            "statusCode": 500,
            "body": {
                "status": "inference_unavailable"
            }
        }
