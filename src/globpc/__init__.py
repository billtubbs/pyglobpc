"""Global Predictive Control (GlobPC).

A Python implementation of the model-based predictive control framework
of Desbiens et al., following the notation of the course notes
*Model-Based Predictive Control: A General Framework* (Université Laval,
2016). See PLAN.md and NOTATION.md.
"""

from .constraints import Constraints, QPParams
from .controller import (
    GlobPC,
    GlobPCParams,
    GlobPCState,
    StepInfo,
    SubController,
    globpc_compute,
    globpc_initial_state,
    globpc_params,
    globpc_update,
)
from .estimation import (
    LinearEstimator,
    disturbance_model,
    innovations_model,
    kalman_filter,
    output_pred_mat,
    stochastic_estimator,
)
from .law import delta_mats, unconstrained_gains, weight_matrix
from .models import (
    SSArrays,
    as_ss_arrays,
    integrators,
    is_stable,
    ss_scale,
    ss_series,
    static_gain,
)
from .plotting import make_io_plots
from .prediction import (
    future_sequence,
    pred_mats,
    ref_pred_mats,
    stoch_pred_mats,
    stoch_pred_update_mats,
)
from .simulation import SimResults, simulate, to_dataframe

__all__ = [
    "Constraints",
    "GlobPC",
    "GlobPCParams",
    "GlobPCState",
    "LinearEstimator",
    "SSArrays",
    "SimResults",
    "StepInfo",
    "QPParams",
    "SubController",
    "as_ss_arrays",
    "delta_mats",
    "disturbance_model",
    "future_sequence",
    "globpc_compute",
    "globpc_initial_state",
    "globpc_params",
    "globpc_update",
    "innovations_model",
    "integrators",
    "is_stable",
    "kalman_filter",
    "make_io_plots",
    "output_pred_mat",
    "pred_mats",
    "ref_pred_mats",
    "ss_scale",
    "simulate",
    "ss_series",
    "static_gain",
    "stoch_pred_mats",
    "stoch_pred_update_mats",
    "stochastic_estimator",
    "to_dataframe",
    "unconstrained_gains",
    "weight_matrix",
]
