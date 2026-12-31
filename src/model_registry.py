
"""Model registration and controlled approval."""

import argparse
import json
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from src.config import load_config, project_paths
from src.data_pipeline import sha

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "FinDocCreditRisk"

mlflow.set_tracking_uri(
    "sqlite:///" + (ROOT / "mlflow.db").as_posix()
)

client = MlflowClient()


def register():
    config = load_config("configs/assignment_config.json")
    paths = project_paths(config)

    report_path = ROOT / "evidence" / "gate_success.json"
    report = json.loads(report_path.read_text())

    model_path = paths["model"] / "model.joblib"
    manifest_path = paths["gold"] / "manifest.json"

    if (
        report.get("gate_passed") is not True
        or report.get("registration_eligible") is not True
        or report.get("failure_test") is not False
        or not all(report["gate"].values())
    ):
        raise RuntimeError("Registration blocked by quality gate")

    if report["model_sha256"] != sha(model_path):
        raise RuntimeError("Model checksum mismatch")

    if report["manifest_sha256"] != sha(manifest_path):
        raise RuntimeError("Manifest checksum mismatch")

    if report["criteria"] != config["quality_gate"]:
        raise RuntimeError("Quality criteria mismatch")

    mlflow.set_experiment("findoc-model-release")

    with mlflow.start_run() as run:
        mlflow.log_artifact(str(model_path), "model")
        mlflow.log_artifact(
            str(paths["model"] / "metadata.json"), "model"
        )
        mlflow.log_artifact(str(manifest_path), "model")
        mlflow.log_artifact(str(report_path), "evaluation")
        mlflow.log_metrics(report["metrics"])

        model_uri = mlflow.get_artifact_uri("model")

        registered = client.create_model_version(
            name=MODEL_NAME,
            source=model_uri,
            run_id=run.info.run_id
        )

    version = registered.version

    client.set_model_version_tag(
        MODEL_NAME, version, "approval_status", "Pending"
    )

    client.set_model_version_tag(
        MODEL_NAME, version, "model_sha256",
        report["model_sha256"]
    )

    client.set_model_version_tag(
        MODEL_NAME, version, "quality_gate", "Passed"
    )

    print(f"Registered model: {MODEL_NAME}")
    print(f"Registry version: {version}")
    print("Approval status: Pending")


def approve(version):
    model = client.get_model_version(MODEL_NAME, version)

    if model.tags.get("quality_gate") != "Passed":
        raise RuntimeError("Model has not passed evaluation")

    if model.tags.get("approval_status") != "Pending":
        raise RuntimeError("Model is not pending approval")

    client.set_model_version_tag(
        MODEL_NAME, version, "approval_status", "Approved"
    )

    client.set_registered_model_alias(
        MODEL_NAME, "approved", version
    )

    print(f"Approved model version: {version}")


def inspect():
    versions = client.search_model_versions(
        f"name = '{MODEL_NAME}'"
    )

    for model in versions:
        print(json.dumps({
            "name": model.name,
            "version": model.version,
            "status": model.status,
            "approval_status": model.tags.get(
                "approval_status", "Unknown"
            ),
            "model_sha256": model.tags.get("model_sha256"),
            "source": model.source
        }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "action",
        choices=["register", "approve", "inspect"]
    )

    parser.add_argument("--version")
    args = parser.parse_args()

    if args.action == "register":
        register()

    elif args.action == "approve":
        if not args.version:
            parser.error("--version is required")

        approve(args.version)

    else:
        inspect()
