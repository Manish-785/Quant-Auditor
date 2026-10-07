"""Strategy templates (context.md section 5.1): 11 clean templates in 4 families."""

from auditor.templates.base import (
    BACKTEST_MARKER,
    RenderedCode,
    Template,
    TemplateInstance,
    execute,
    render_source,
)
from auditor.templates.cross_sectional import LOW_VOL, MOMENTUM, REVERSAL
from auditor.templates.ml import ML_LOGISTIC, ML_RANDOM_FOREST, ML_WALK_FORWARD
from auditor.templates.single_asset import MA_CROSSOVER, RSI_REVERSION
from auditor.templates.stat_arb import PAIRS_ZSCORE, VOL_TARGET, ZSCORE_REVERSION

TEMPLATES: dict[str, Template] = {
    t.name: t
    for t in (
        MA_CROSSOVER,
        RSI_REVERSION,
        MOMENTUM,
        LOW_VOL,
        REVERSAL,
        PAIRS_ZSCORE,
        VOL_TARGET,
        ZSCORE_REVERSION,
        ML_LOGISTIC,
        ML_RANDOM_FOREST,
        ML_WALK_FORWARD,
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
