"""Strategy templates (context.md section 5.1). Week 1: 8 clean templates, 2 per family."""

from auditor.templates.base import (
    BACKTEST_MARKER,
    RenderedCode,
    Template,
    TemplateInstance,
    execute,
    render_source,
)
from auditor.templates.cross_sectional import LOW_VOL, MOMENTUM
from auditor.templates.ml import ML_LOGISTIC, ML_RANDOM_FOREST
from auditor.templates.single_asset import MA_CROSSOVER, RSI_REVERSION
from auditor.templates.stat_arb import PAIRS_ZSCORE, VOL_TARGET

TEMPLATES: dict[str, Template] = {
    t.name: t
    for t in (
        MA_CROSSOVER,
        RSI_REVERSION,
        MOMENTUM,
        LOW_VOL,
        PAIRS_ZSCORE,
        VOL_TARGET,
        ML_LOGISTIC,
        ML_RANDOM_FOREST,
    )
}

__all__ = [
    "BACKTEST_MARKER",
    "TEMPLATES",
    "RenderedCode",
    "Template",
    "TemplateInstance",
    "execute",
    "render_source",
]
