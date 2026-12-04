"""``polyref.compare``: pure statistics and report rendering."""

from __future__ import annotations

from .criteria import DEFAULT_CRITERIA, evaluate, load_criteria
from .stats import CompareOptions, Comparison, compare

__all__ = ["DEFAULT_CRITERIA", "CompareOptions", "Comparison", "compare", "evaluate", "load_criteria"]
