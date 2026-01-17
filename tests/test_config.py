import yaml
from pathlib import Path


def test_train_yaml_has_required_keys():
    cfg_path = Path("config/train.yaml")
    assert cfg_path.exists(), "config/train.yaml is missing"

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    assert "data" in cfg
    assert "split" in cfg
    assert "model" in cfg
    assert "artifacts_dir" in cfg

    assert "kind" in cfg["data"]
    assert "path" in cfg["data"]
    assert "target" in cfg["data"]

    assert "test_size" in cfg["split"]
    assert "random_state" in cfg["split"]

    assert "name" in cfg["model"]
    assert "max_iter" in cfg["model"]
