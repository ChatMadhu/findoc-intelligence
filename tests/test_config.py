import pytest
from src.config import load_config, validate_config, project_paths
from src.logging_config import configure_logging


def test_config():
    c = load_config()
    assert c["training"]["seed"] == 42
    assert c["quality_gate"]["min_roc_auc"] == .8


@pytest.mark.parametrize("section,key,value", [
    ("training", "cv_folds", 1), ("training", "n_jobs", True),
    ("dataset", "source_sha256", "bad"), ("model", "version", "../v1"),
    ("quality_gate", "min_roc_auc", float("nan")),
    ("quality_gate", "require_input_contract", False),
    ("logging", "level", "INVALID"),
])
def test_invalid_config(section, key, value):
    c = load_config()
    c[section][key] = value
    with pytest.raises(ValueError):
        validate_config(c)


def test_missing_config(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.json")


def test_missing_setting():
    c = load_config()
    del c["training"]["seed"]
    with pytest.raises(ValueError):
        validate_config(c)


def test_paths(tmp_path):
    paths = project_paths(load_config(), tmp_path)
    assert paths["gold"].name.endswith("_schema_v2_features_v1")
    assert paths["model"].name.endswith("_features_v1_model_v1")
    assert not paths["model"].exists()


def test_logging():
    logger = configure_logging()
    count = len(logger.handlers)
    assert configure_logging("DEBUG") is logger
    assert len(logger.handlers) == count
    assert logger.level == 10
    with pytest.raises(ValueError):
        configure_logging("INVALID")
