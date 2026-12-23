import os

import pytest
from pydantic import ValidationError

from text2sql import paths
from text2sql.config import ModelCheckConfig, load_config


def test_unknown_config_field_is_rejected(tmp_path):
    file = tmp_path / "bad.yaml"
    file.write_text("model: b\nprompt: c\nname: a\ndownload_gb: 1\nx: 5\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(file, ModelCheckConfig)


def test_require_free_space_keeps_reserve(monkeypatch):
    monkeypatch.setattr(paths, "free_gb", lambda path: 10.0)
    paths.require_free_space(2.0)
    with pytest.raises(paths.NotEnoughDiskError):
        paths.require_free_space(2.1)


def test_project_cache_stays_inside_project(monkeypatch):
    monkeypatch.setenv("HF_HOME", "/somewhere/else")
    paths.use_project_cache()
    assert os.environ["HF_HOME"] == str(paths.PROJECT_ROOT / ".cache" / "huggingface")
