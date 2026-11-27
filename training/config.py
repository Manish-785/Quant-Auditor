"""Validated run configuration (the design notes section 6.2).

Every Kaggle notebook and local script loads its settings through :func:`load_config`, so a
typo or an invalid value fails at startup instead of hours into a GPU session.

Usage::

    from training.config import load_config
    cfg = load_config("training/configs/auditor-sft.yaml", overrides=["train.lr=1e-4"])

CLI (prints the validated config and its hash)::

    python -m training.config training/configs/auditor-sft.yaml --set train.lr=1e-4
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

COMPONENT_BY_TASK = {"audit": "auditor", "extract": "extractor"}
KAGGLE_SESSION_CAP_HOURS = 9.0


class _Strict(BaseModel):
    # extra="forbid": an unknown (e.g. misspelled) key is an error, not silently ignored.
    model_config = ConfigDict(extra="forbid")


class RunCfg(_Strict):
    name: str
    task: Literal["audit", "extract"]
    seed: int = 3407
    output_dir: str


class ModelCfg(_Strict):
    base: str
    load_in_4bit: bool = True
    dtype: Literal["float16", "float32"] = "float16"
    max_seq_length: int = Field(4096, gt=0)

    @field_validator("dtype", mode="before")
    @classmethod
    def _no_bf16(cls, v: Any) -> Any:
        if isinstance(v, str) and v.lower() in {"bfloat16", "bf16"}:
            raise ValueError("Kaggle T4 GPUs have no bf16 support; use float16 (the design notes §8)")
        return v


class LoraCfg(_Strict):
    r: int = Field(16, gt=0)
    alpha: int = Field(16, gt=0)
    dropout: float = Field(0.0, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(min_length=1)


class DataCfg(_Strict):
    dataset: str = Field(pattern=r"^qa-(auditor|extractor)-[a-z0-9][a-z0-9-]*$")
    version: int = Field(ge=1)
    train_split: str = "train"
    eval_split: str = "val"


class TrainCfg(_Strict):
    method: Literal["sft", "grpo"]
    epochs: float | None = Field(None, gt=0)
    max_steps: int | None = Field(None, gt=0)
    batch_size: int = Field(1, gt=0)
    grad_accum: int = Field(1, gt=0)
    lr: float = Field(gt=0)
    warmup_ratio: float = Field(0.0, ge=0.0, lt=1.0)
    save_every_steps: int = Field(100, gt=0)
    max_session_hours: float = Field(8.5, gt=0)
    resume: str = "auto"  # "auto" | "never" | path to a checkpoint

    @field_validator("max_session_hours")
    @classmethod
    def _below_session_cap(cls, v: float) -> float:
        if v >= KAGGLE_SESSION_CAP_HOURS:
            raise ValueError(
                f"max_session_hours must be < {KAGGLE_SESSION_CAP_HOURS} so the job checkpoints "
                "and stops before Kaggle kills the session"
            )
        return v

    @model_validator(mode="after")
    def _has_length(self) -> TrainCfg:
        if self.epochs is None and self.max_steps is None:
            raise ValueError("set train.epochs or train.max_steps")
        return self


class GrpoCfg(_Strict):
    num_generations: int = Field(8, ge=2)
    max_completion_length: int = Field(512, gt=0)
    reward_weights: dict[str, float] = Field(min_length=1)


class InferenceCfg(_Strict):
    engine: Literal["vllm", "llamacpp", "transformers"] = "vllm"
    gpu_memory_utilization: float = Field(0.6, gt=0.0, le=1.0)
    json_schema: str


class LoggingCfg(_Strict):
    runs_md: str = "training/runs.md"


class Config(_Strict):
    run: RunCfg
    model: ModelCfg
    lora: LoraCfg
    data: DataCfg
    train: TrainCfg
    grpo: GrpoCfg | None = None
    inference: InferenceCfg
    logging: LoggingCfg = LoggingCfg()

    @property
    def component(self) -> str:
        return COMPONENT_BY_TASK[self.run.task]

    @model_validator(mode="after")
    def _cross_checks(self) -> Config:
        comp = self.component
        if not self.data.dataset.startswith(f"qa-{comp}-"):
            raise ValueError(f"data.dataset {self.data.dataset!r} is not a {comp} dataset")
        if self.train.method == "grpo" and self.grpo is None:
            raise ValueError("train.method is 'grpo' but the grpo section is missing")
        check_run_name(self.run.name, comp, self.train.method, self.data.version, self.run.seed)
        return self

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def hash(self) -> str:
        """Short, stable hash of the full config, for runs.md and checkpoint folders."""
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:10]


# ---------------------------------------------------------------------------- run names (§6.3)

_MODEL_SHORT = re.compile(r"^[a-z0-9][a-z0-9.]*(-[a-z0-9.]+)*$")


def make_run_name(component: str, method: str, model: str, data_version: int, seed: int) -> str:
    """``{component}-{method}-{model}-d{data_version}-s{seed}``, e.g. auditor-sft-q3-4b-d1-s3407."""
    if not _MODEL_SHORT.match(model):
        raise ValueError(f"model short name {model!r} must be lowercase, e.g. 'q3-4b'")
    return f"{component}-{method}-{model}-d{data_version}-s{seed}"


def check_run_name(name: str, component: str, method: str, data_version: int, seed: int) -> None:
    prefix, suffix = f"{component}-{method}-", f"-d{data_version}-s{seed}"
    model = name[len(prefix) : len(name) - len(suffix)] if len(name) > len(prefix + suffix) else ""
    if not (name.startswith(prefix) and name.endswith(suffix) and _MODEL_SHORT.match(model)):
        raise ValueError(
            f"run.name {name!r} does not match the config; expected "
            f"'{prefix}<model>{suffix}' (the design notes §6.3)"
        )


# ---------------------------------------------------------------------------- loading


def apply_overrides(raw: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply ``dotted.key=value`` overrides; values are parsed as YAML (``1e-4`` -> float)."""
    out = copy.deepcopy(raw)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override {item!r} must look like key.sub=value")
        key, value = item.split("=", 1)
        parts = key.strip().split(".")
        node = out
        for p in parts[:-1]:
            if not isinstance(node.get(p), dict):
                node[p] = {}
            node = node[p]
        parsed = yaml.safe_load(value)
        # YAML 1.1 reads "1e-4" as a string; accept it as a number.
        if isinstance(parsed, str):
            try:
                parsed = float(parsed)
            except ValueError:
                pass
        node[parts[-1]] = parsed
    return out


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return Config.model_validate(apply_overrides(raw, overrides))


def _main() -> None:
    ap = argparse.ArgumentParser(description="Validate a run config and print it.")
    ap.add_argument("path")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(args.path, args.overrides)
    print(yaml.safe_dump(cfg.to_dict(), sort_keys=False).rstrip())
    print(f"# config hash: {cfg.hash()}")


if __name__ == "__main__":
    _main()
