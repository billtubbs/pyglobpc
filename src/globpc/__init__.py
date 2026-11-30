"""Global Predictive Control (GlobPC).

A Python implementation of the model-based predictive control framework
of Desbiens et al., following the notation of the course notes
*Model-Based Predictive Control: A General Framework* (Université Laval,
2016). See PLAN.md and NOTATION.md.
"""

from .models import SSArrays, as_ss_arrays, is_stable
from .prediction import pred_mats

__all__ = ["SSArrays", "as_ss_arrays", "is_stable", "pred_mats"]
