"""The pipeline experiment (the design notes sections 1, 4, 9): fundamental strategies run on facts the extractor read from
10-Ks instead of XBRL, and how extraction errors change their results.

* :mod:`pipeline.tables`: fundamentals tables from extractor examples: the gold targets (an error-free extractor: the
  XBRL values printed in the same excerpts) or a model's outputs, in the schema of the XBRL table;
* :mod:`pipeline.strategies`: annual versions of the fundamental templates (the extractor reads 10-Ks) and running a
  template instance on a given table;
* :mod:`pipeline.inject`: controlled extraction errors (scale, sign, value, missing) at a given rate;
* ``scripts/run_pipeline.py``: the experiment.
"""
