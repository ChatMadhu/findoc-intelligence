
import argparse
import json
import numpy as np

from src.config import load_config, project_paths
from src.data_pipeline import load_manifest, load_table, sha
from src.predict import load_bundle, predict_raw, predict_features
from src.feature_engineering import INPUT_COLS
from src.evaluate import metrics, quality_gate
from src.audit import robustness


def run_pipeline(force_failure=False):
    config = load_config("configs/assignment_config.json")
    paths = project_paths(config)

    gold = paths["gold"]
    model = paths["model"]

    manifest = load_manifest(config, gold)
    bundle = load_bundle(model, gold / "manifest.json")

    validation = load_table(gold, manifest, "validation")
    raw = validation[INPUT_COLS]
    labels = validation[manifest["target"]]

    probabilities = predict_raw(bundle, raw)

    np.testing.assert_allclose(
        probabilities,
        predict_features(bundle, validation[bundle["features"]]),
        rtol=1e-6,
        atol=1e-8
    )

    checks = robustness(bundle, raw.iloc[:16])

    result = metrics(
        labels,
        probabilities,
        bundle["threshold"]
    )

    # Deliberately stricter criterion for the local failure test.
    if force_failure:
        config["quality_gate"]["min_roc_auc"] = 1.0

    gate = quality_gate(
        result,
        float(labels.mean()),
        all(checks.values()),
        config
    )

    passed = all(gate.values())

    report = {
        "model_version": config["model"]["version"],
        "model_sha256": sha(model / "model.joblib"),
        "manifest_sha256": sha(gold / "manifest.json"),
        "failure_test": force_failure,
        "metrics": result,
        "criteria": config["quality_gate"],
        "robustness_checks": checks,
        "gate": gate,
        "gate_passed": passed,
        "registration_eligible": passed and not force_failure
    }

    evidence = paths["model"].parents[2] / "evidence"
    evidence.mkdir(parents=True, exist_ok=True)

    filename = (
        "gate_failure.json"
        if force_failure
        else "gate_success.json"
    )

    (evidence / filename).write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    print(json.dumps(report, indent=2))

    if passed and not force_failure:
        print("QUALITY GATE PASSED")
        print("Model is eligible for registration.")
        return 0

    print("QUALITY GATE FAILED")
    print("Model registration blocked.")
    return 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-failure", action="store_true")
    args = parser.parse_args()

    raise SystemExit(run_pipeline(args.force_failure))
