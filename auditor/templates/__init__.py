"""Strategy templates (the design notes section 5.1): 13 clean templates in 4 families, two of them
in the library code style (``backtesting.py``, :mod:`.library`), in ``TEMPLATES``; and the
pipeline's fundamental templates (:mod:`.fundamental`, on the fundamentals table and its
companies' prices) in ``FUNDAMENTAL_TEMPLATES``, kept apart so the auditor datasets and their
tests (``TEMPLATES``) are unchanged. ``ALL_TEMPLATES`` finds any template by name."""

from auditor.templates.base import (
    BACKTEST_MARKER,
    RenderedCode,
    Template,
    TemplateInstance,
    execute,
    render_source,
)
from auditor.templates.cross_sectional import LOW_VOL, MOMENTUM, REVERSAL
from auditor.templates.fundamental import PROFITABILITY, QUALITY_ROE
from auditor.templates.library import MA_CROSSOVER_LIB, RSI_REVERSION_LIB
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
        MA_CROSSOVER_LIB,
        RSI_REVERSION_LIB,
    )
}

FUNDAMENTAL_TEMPLATES: dict[str, Template] = {t.name: t for t in (QUALITY_ROE, PROFITABILITY)}
ALL_TEMPLATES: dict[str, Template] = {**TEMPLATES, **FUNDAMENTAL_TEMPLATES}

__all__ = [
    "ALL_TEMPLATES",
    "FUNDAMENTAL_TEMPLATES",
    "BACKTEST_MARKER",
    "TEMPLATES",
    "RenderedCode",
    "Template",
    "TemplateInstance",
    "execute",
    "render_source",
]
