"""Smoke tests: packages import and configs are readable."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_import_core():
    import stereo_core

    assert stereo_core.__version__


def test_import_api():
    import api

    assert api.__version__


def test_configs_exist_and_parse():
    import yaml

    with open(ROOT / "configs" / "preprocessing.yaml") as fh:
        pre = yaml.safe_load(fh)
    assert pre["rectification"]["enabled"] is True

    with open(ROOT / "configs" / "stereo" / "sgbm_tuned.json") as fh:
        sgbm = json.load(fh)
    assert sgbm["engine"] == "sgbm"

    with open(ROOT / "configs" / "stereo" / "bm_baseline.json") as fh:
        bm = json.load(fh)
    assert bm["engine"] == "bm"


def test_project_tree():
    for rel in [
        "src/stereo_core",
        "src/api",
        "src/web/templates",
        "src/web/static",
        "configs/calibration",
        "samples",
        "scripts",
        "tests",
        "docs/screenshots",
    ]:
        assert (ROOT / rel).is_dir(), rel
