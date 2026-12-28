"""Load validated settings without creating files or starting training."""
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    path = Path(path) if path is not None else ROOT / "configs" / "model_config.json"
    with path.open(encoding="utf-8") as stream:
        config = json.load(stream)
    validate_config(config)
    return config


def validate_config(config):
    def integer(value, name, minimum=1):
        if type(value) is not int or value < minimum:
            raise ValueError(f"Invalid {name}")

    def probability(value, name):
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"Invalid {name}")

    try:
        d, t, m, g = (config[k] for k in ("dataset", "training", "model", "quality_gate"))
        if d["uci_id"] != 350 or d["target"] != "DEFAULT_NEXT_MONTH":
            raise ValueError("Unexpected dataset or target")
        if not re.fullmatch(r"[0-9a-f]{64}", d["source_sha256"]):
            raise ValueError("Invalid source fingerprint")
        for value in (d["schema_version"], d["feature_version"], m["version"]):
            if not re.fullmatch(r"v[1-9][0-9]*", value):
                raise ValueError("Invalid version")
        for key in ("seed", "n_jobs", "cv_folds", "optuna_trials"):
            integer(t[key], key, {"seed": 0, "cv_folds": 2}.get(key, 1))
        probability(t["min_recall"], "training recall")
        if m["type"] != "xgboost" or type(m["weighted"]) is not bool:
            raise ValueError("Invalid model specification")
        p = m["params"]
        integer(p["n_estimators"], "n_estimators")
        integer(p["max_depth"], "max_depth")
        probability(p["learning_rate"], "learning_rate")
        if p["eval_metric"] != "logloss" or p["tree_method"] != "hist":
            raise ValueError("Unexpected XGBoost settings")
        for key in ("min_roc_auc", "min_recall"):
            probability(g[key], key)
        for key in ("require_ap_above_baseline", "require_brier_below_baseline", "require_input_contract"):
            if g[key] is not True:
                raise ValueError(f"Required gate disabled: {key}")
        if config["logging"]["level"] not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            raise ValueError("Invalid log level")
        tracking = config["tracking"]
        if not isinstance(tracking["experiment"], str) or not tracking["experiment"].strip() or tracking["database"] != "mlflow.db":
            raise ValueError("Invalid tracking configuration")
    except (KeyError, TypeError) as exc:
        raise ValueError("Missing or malformed configuration") from exc


def project_paths(config, root=ROOT):
    validate_config(config)
    root = Path(root).resolve()
    d, m = config["dataset"], config["model"]
    prefix = f"uci{d['uci_id']}_{d['source_sha256']}"
    return {
        "raw": root / "data" / "raw",
        "interim": root / "data" / "interim",
        "gold": root / "data" / "processed" / f"{prefix}_schema_{d['schema_version']}_features_{d['feature_version']}",
        "model": root / "artifacts" / "models" / f"{prefix}_features_{d['feature_version']}_model_{m['version']}",
        "tracking_db": root / config["tracking"]["database"],
    }
