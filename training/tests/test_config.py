from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from training.config import Config, apply_overrides, load_config, make_run_name

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = sorted((ROOT / "training" / "configs").glob("*.yaml"))


def _raw(name: str = "auditor-sft.yaml") -> dict:
    return yaml.safe_load((ROOT / "training" / "configs" / name).read_text())


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_shipped_configs_are_valid(path):
    cfg = load_config(path)
    assert (ROOT / cfg.inference.json_schema).exists(), "json_schema path must exist in repo"


def test_sft_defaults_match_context_draft():
    cfg = load_config(ROOT / "training/configs/auditor-sft.yaml")
    assert cfg.model.base == "Qwen/Qwen3-4B-Instruct-2507"
    assert cfg.model.dtype == "float16"
    assert cfg.train.lr == pytest.approx(2e-4)
    assert cfg.component == "auditor"
    assert cfg.run.name == make_run_name("auditor", "sft", "q3-4b", 1, 3407)


def test_overrides_parse_numbers_and_nested_keys():
    cfg = load_config(
        ROOT / "training/configs/auditor-sft.yaml",
        ["train.lr=1e-4", "train.max_steps=50", "train.epochs=null"],
    )
    assert cfg.train.lr == pytest.approx(1e-4)
    assert cfg.train.max_steps == 50 and cfg.train.epochs is None


def test_override_changes_hash():
    a = load_config(ROOT / "training/configs/auditor-sft.yaml")
    b = load_config(ROOT / "training/configs/auditor-sft.yaml", ["train.lr=1e-4"])
    assert a.hash() != b.hash()
    assert a.hash() == load_config(ROOT / "training/configs/auditor-sft.yaml").hash()


@pytest.mark.parametrize(
    "override, msg",
    [
        ("model.dtype=bfloat16", "bf16"),
        ("train.max_session_hours=9", "max_session_hours"),
        ("train.lrr=1e-4", "Extra inputs"),  # typo in key
        ("run.seed=1", "run.name"),  # name no longer matches seed
        ("data.dataset=qa-extractor-data", "not a auditor dataset"),
        ("train.method=grpo", "grpo section is missing"),
        ("train.epochs=null", "epochs or train.max_steps"),
    ],
)
def test_invalid_configs_fail_fast(override, msg):
    raw = apply_overrides(_raw(), [override])
    with pytest.raises(ValidationError, match=msg):
        Config.model_validate(raw)


def test_bad_model_short_name():
    with pytest.raises(ValueError):
        make_run_name("auditor", "sft", "Qwen3_4B", 1, 3407)
