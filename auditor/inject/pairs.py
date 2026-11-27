"""Matched pairs: a flawed item and its clean control, with line labels and effect-based
severity (the design notes sections 5 and 5.1).

``make_pair(template, flaws, seed, prices)``:

1. samples a clean instance (``seed``) and prepares it for the flaws (:mod:`.flaws`);
2. renders the flawed code (flaws injected) and the control (``fix`` of the flawed knobs);
3. checks the two texts differ only inside the flaws' slots, and labels each flaw with the
   first line where its slot differs (the line where the flaw takes effect);
4. runs both on real prices and measures each flaw's effect with the diagnostic that targets
   it, run on the flawed code (its change is exactly that flaw's fix, so it compares with the
   run with only that flaw fixed); the diagnostic's result sets the severity. Look-ahead is
   measured against its true fix instead (no diagnostic can know which line looks ahead);
5. with ``evidence=True``, runs every applicable diagnostic on both items (what the auditor
   will see), so flawed and clean items carry the same kinds of evidence.

Instances whose clean control barely trades in the reported period are rejected (they carry
no information about any flaw); :func:`make_pair` raises :class:`Degenerate`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from auditor.inject import effects as fx
from auditor.inject.flaws import FLAWS, fix, inject, is_clean, prepare
from auditor.metrics import annual_turnover, total_return
from auditor.templates import RenderedCode, Template, TemplateInstance
from auditor.types import BacktestResult

MIN_TRADES = 4  # trades of the clean control in the reported period
MIN_REPORT_DAYS = 252


class Degenerate(ValueError):
    """The sampled instance is unusable for a pair (e.g. never trades when reported)."""


@dataclass
class Finding:
    flaw_type: str
    line: int
    slots: list[str]
    line_span: list[int]  # first and last line of the slot holding ``line`` (flawed code)
    slot_spans: dict[str, list[int]]  # every changed slot of this flaw -> [first, last]
    severity: str
    effect: dict[str, Any]
    diagnostic: str  # the diagnostic whose result is the evidence for this finding


@dataclass
class Pair:
    pair_id: str
    template: str
    family: str
    flaws: list[str]
    seed: int
    params: dict[str, Any]
    flawed_knobs: dict[str, Any]
    control_knobs: dict[str, Any]
    flawed_code: str
    control_code: str
    findings: list[Finding]
    flawed_metrics: dict[str, Any]
    control_metrics: dict[str, Any]
    variant: dict[str, Any] = field(default_factory=dict)
    flawed_evidence: dict[str, Any] = field(default_factory=dict)
    control_evidence: dict[str, Any] = field(default_factory=dict)

    def items(self) -> list[dict[str, Any]]:
        """The two dataset items: the flawed code with its findings, the control with none."""
        common = {
            "pair_id": self.pair_id,
            "template": self.template,
            "family": self.family,
            "injected": list(self.flaws),
            "seed": self.seed,
            "params": _jsonable(self.params),
            "variant": _jsonable(self.variant),
        }
        flawed = {
            **common,
            "id": f"{self.pair_id}:flawed",
            "role": "flawed",
            "verdict": "flawed",
            "knobs": _jsonable(self.flawed_knobs),
            "code": self.flawed_code,
            "n_lines": len(self.flawed_code.splitlines()),
            "findings": [_jsonable(asdict(f)) for f in self.findings],
            "metrics": _jsonable(self.flawed_metrics),
            "diagnostics": _jsonable(self.flawed_evidence),
        }
        control = {
            **common,
            "id": f"{self.pair_id}:control",
            "role": "control",
            "verdict": "clean",
            "knobs": _jsonable(self.control_knobs),
            "code": self.control_code,
            "n_lines": len(self.control_code.splitlines()),
            "findings": [],
            "metrics": _jsonable(self.control_metrics),
            "diagnostics": _jsonable(self.control_evidence),
        }
        return [flawed, control]


# ------------------------------------------------------------------ text diff and line labels


def _skeleton(rc: RenderedCode) -> list[str]:
    lines = rc.text.splitlines()
    for name, (first, last) in sorted(rc.slot_lines.items(), key=lambda kv: -kv[1][0]):
        lines[first - 1 : last] = [f"\0slot:{name}"]
    return lines


def changed_slots(flawed: RenderedCode, control: RenderedCode) -> dict[str, tuple[int, int, int]]:
    """``slot -> (first differing line, slot's first line, slot's last line)`` in the flawed
    code, for every slot whose text differs. Raises if anything outside slots differs."""
    if set(flawed.slot_lines) != set(control.slot_lines):
        raise AssertionError("flawed and control render different slots")
    if _skeleton(flawed) != _skeleton(control):
        raise AssertionError("flawed and control differ outside their slots")
    out = {}
    for name, (first, last) in flawed.slot_lines.items():
        a, b = flawed.lines_of(name), control.lines_of(name)
        if a == b:
            continue
        i = next(
            (j for j, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b))
        )
        out[name] = (first + min(i, len(a) - 1), first, last)
    return out


# ------------------------------------------------------------------ metrics


def summary(result: BacktestResult) -> dict[str, Any]:
    r = fx.restrict(result)
    ret = r.net_returns
    out = {
        "report_start": str(fx.report_start(result).date()),
        "sharpe": fx.annual_sharpe(ret),  # 0 with no variance, as in the diagnostics
        "total_return": total_return(ret),
        "annual_turnover": annual_turnover(r),
        "n_trades": len(r.trades),
        "n_days": len(ret),
    }
    if "accuracy" in result.meta:
        out["accuracy"] = result.meta["accuracy"]
        out["n_scored"] = result.meta["n_scored"]
    return out


# flaw -> the diagnostic that measures it (look-ahead: see ``_lookahead_effect``)
MEASURED_BY = {
    "COSTS_MISSING": "cost_test",
    "SAME_BAR_FILL": "fill_lag_test",
    "IN_SAMPLE_REPORT": "oos_test",
    "FULL_SAMPLE_FIT": "expanding_refit_test",
    "FWD_LABEL_OVERLAP": "purge_test",
    "SHUFFLED_CV": "time_split_test",
    "HINDSIGHT_UNIVERSE": "universe_test",
}
LOOKAHEAD_EVIDENCE = ("truncation_test", "shift_test")
# measured against the true fix (no knob-free diagnostic can know which line leaks): the
# look-ahead and the fundamentals dated before they were public, both shown by truncation
TRUE_FIX_MEASURED = ("LOOKAHEAD_SHIFT", "PUBLICATION_LAG")


def _lookahead_effect(flawed: BacktestResult, fixed: BacktestResult) -> dict[str, Any]:
    """Look-ahead against its true fix (the leaking line repaired), same reported days."""
    out = fx.paired_sharpe_test(fx.reported_returns(flawed), fx.reported_returns(fixed))
    return {**out, "z": float(np.clip(out["z"], -99.0, 99.0))}


# ------------------------------------------------------------------ pairs


def make_pair(
    template: Template,
    flaws: tuple[str, ...],
    seed: int,
    prices: pd.DataFrame,
    evidence: bool = True,
) -> Pair:
    flaws = tuple(flaws)
    inst = prepare(template.sample(seed), flaws, np.random.default_rng([seed, 7]))
    flawed_knobs = inject(inst, flaws)
    control_knobs = fix(inst, flawed_knobs, flaws)
    if not is_clean(inst, control_knobs):
        raise AssertionError(f"control for {flaws} is not clean: {control_knobs}")
    if is_clean(inst, flawed_knobs):
        raise AssertionError(f"injecting {flaws} left the knobs clean")
    flawed_rc, control_rc = inst.render(**flawed_knobs), inst.render(**control_knobs)
    changed = changed_slots(flawed_rc, control_rc)

    control = inst.run(prices, **control_knobs)
    rc = fx.restrict(control)
    if len(rc.trades) < MIN_TRADES or len(rc.net_returns) < MIN_REPORT_DAYS:
        raise Degenerate(f"control trades {len(rc.trades)} times in {len(rc.net_returns)} days")
    flawed = inst.run(prices, **flawed_knobs)
    if len(fx.restrict(flawed).trades) == 0:  # nothing to measure; its evidence would be
        raise Degenerate("the flawed run never trades in the reported period")  # all null

    from auditor import diagnostics as dg  # imported here: diagnostics imports this package

    as_written = TemplateInstance(template, inst.params, flawed_knobs)
    as_control = TemplateInstance(template, inst.params, control_knobs)
    flawed_evidence: dict[str, Any] = {}
    findings, covered = [], set()
    for name in flaws:
        own = {s: v for s, v in changed.items() if s in FLAWS[name].slots}
        if not own:
            raise AssertionError(f"{name} changed none of its slots {sorted(FLAWS[name].slots)}")
        covered |= set(own)
        if name in TRUE_FIX_MEASURED:
            fixed = (
                control if len(flaws) == 1 else inst.run(prices, **fix(inst, flawed_knobs, (name,)))
            )
            effect = _lookahead_effect(flawed, fixed)
            diagnostic = LOOKAHEAD_EVIDENCE[0]
        else:
            diagnostic = MEASURED_BY[name]
            result = dg.DIAGNOSTIC_FUNCTIONS[diagnostic](as_written, prices)
            flawed_evidence[diagnostic] = result
            effect = {**dg.effect(result), "diagnostic_details": result["details"],
                      "before": result["before"], "after": result["after"]}  # fmt: skip
        line, first, last = min(own.values())
        findings.append(
            Finding(
                flaw_type=name,
                line=line,
                slots=sorted(own),
                line_span=[first, last],
                slot_spans={s: [v[1], v[2]] for s, v in sorted(own.items())},
                severity=fx.severity_from_effect(effect),
                effect=effect,
                diagnostic=diagnostic,
            )
        )
    if set(changed) - covered:
        raise AssertionError(
            f"slots {sorted(set(changed) - covered)} changed but no flaw owns them"
        )

    control_evidence: dict[str, Any] = {}
    if evidence:
        for name in dg.applicable(as_written):
            if name not in flawed_evidence:
                flawed_evidence[name] = dg.DIAGNOSTIC_FUNCTIONS[name](as_written, prices)
            control_evidence[name] = dg.DIAGNOSTIC_FUNCTIONS[name](as_control, prices)

    p = inst.params
    return Pair(
        pair_id=f"{template.name}:{'+'.join(flaws)}:{seed}",
        template=template.name,
        family=template.family,
        flaws=list(flaws),
        seed=seed,
        params=dict(p),
        flawed_knobs=flawed_knobs,
        control_knobs=control_knobs,
        flawed_code=flawed_rc.text,
        control_code=control_rc.text,
        findings=findings,
        flawed_metrics=summary(flawed),
        control_metrics=summary(control),
        variant={
            "cost_style": p.get("COST_STYLE"),
            "no_cost_form": p.get("NO_COST_FORM") if "COSTS_MISSING" in flaws else None,
            "lookahead_form": p.get("LOOKAHEAD_FORM") if "LOOKAHEAD_SHIFT" in flaws else None,
            **({"pit_form": p.get("PIT_FORM"),
                "lag_form": p.get("LAG_FORM") if "PUBLICATION_LAG" in flaws else None}
               if "PIT_FORM" in p else {}),  # fmt: skip
            "optimize": bool(p.get("OPTIMIZE")),
            "fill": control_knobs["fill"],
        },
        flawed_evidence=flawed_evidence,
        control_evidence=control_evidence,
    )


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None if math.isnan(x) else ("inf" if x > 0 else "-inf")
    if isinstance(x, pd.Timestamp):
        return str(x.date())
    return x
