import pytest

from recsys.config import Config, ConfigError


def test_load_default_config():
    cfg = Config.load("config/default.yaml")
    assert cfg.get("serving", "port", int) == 8080
    assert cfg.section("model")["embedding_dim"] == 32


def test_env_override(monkeypatch):
    monkeypatch.setenv("RECSYS_SERVING_PORT", "9999")
    cfg = Config.load("config/default.yaml")
    assert cfg.get("serving", "port", int) == 9999


def test_missing_file():
    with pytest.raises(ConfigError):
        Config.load("does/not/exist.yaml")


def test_missing_key():
    cfg = Config.load("config/default.yaml")
    with pytest.raises(ConfigError):
        cfg.get("serving", "nope")
    with pytest.raises(ConfigError):
        cfg.section("nope")


def test_invalid_yaml(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("just a string")
    with pytest.raises(ConfigError):
        Config.load(bad)
