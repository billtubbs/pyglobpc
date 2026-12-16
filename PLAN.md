# GlobPC package — development plan

A Python package implementing Global Predictive Control (GlobPC), the
model-based predictive control framework developed by André Desbiens and
co-workers at Université Laval. It is for both real-time control and
offline simulation and testing, and follows the notation of the 2016
course notes (*Model-Based Predictive Control: A General Framework*) and
the diagram in [images/globpc_diagram.svg](images/globpc_diagram.svg).

Status: draft plan, 29 November 2026; status of the features updated
3 December 2026.

Progress:

- 29 Nov 2026: package skeleton (`pyproject.toml`, `src/globpc/`),
  `NOTATION.md`, model input (`models.py`) and prediction matrices
  E, F (`prediction.py`), with tests against Octave runs of
  `pred_mats.m` and against simulations (40 tests passing).
- 30 Nov 2026: Python design decisions added (below). Reference
  predictors (`ref_pred_mats`, M and N, with optional lookahead via
  `future_sequence`) and the stochastic predictor (`stoch_pred_mats`,
  K and L; `stoch_pred_update_mats`), tested against the course's
  `calcgh.m` in Octave and against simulations (70 tests passing).
- 30 Nov 2026: unconstrained GlobPC: control law (`law.py`: P, Q,
  weight matrices, gains), `SubController`, `GlobPC` with `compute`,
  `update` (applied-u feedback) and `step`, operating points, model
  helpers (`static_gain`, `integrators`, `ss_series`, `ss_scale`).
  Closed-loop tests (84 tests passing).
- 30 Nov 2026: scale factors (u_scale, y_scale, d_scale; models
  converted to scaled units at construction), a check that G_R and
  G_RR are biproper, and the simulation harness (`simulate`,
  `SimResults`, `to_dataframe`) with measured, unmeasured input and
  output disturbances, measurement noise, lookahead and u limits
  (91 tests passing).
- 30 Nov 2026: `make_io_plots` and the first example notebook
  (`notebooks/siso_example.ipynb`: tracking, feedforward with two
  G_RF, DMC vs filtering G_R with measurement noise). Next: `as_lti()`
  (the unconstrained controller as one LTI state-space system, for
  speed, export and analysis), then a reference simulation from the
  course functions in Octave.
- 30 Nov 2026: per-step weights (psi, lam of length Hp*ny, Hc*nu), used
  for DMC's move suppression weights. GlobPC shown to reproduce DMC on
  the dmc-1980 furnace example (dmc-vs-globpc-furnace.ipynb in
  dmc-1980): moves agree to about 1e-4.
- 1 Dec 2026: state estimator for C_R (`estimation.py`):
  `LinearEstimator` (steady-state, filter form), `disturbance_model`
  (integrated disturbances at chosen inputs and outputs),
  `kalman_filter` (DARE) and `innovations_model` (the equivalent G_R).
  `GlobPC(..., estimator=...)` replaces the stochastic predictor; tested
  equal to the G_R route. A test shows the effect of an intermediate
  measurement, as in Froisy (2006), Fig. 4.

## Design decisions

1. **One model input format: discrete-time state space.**
   - All models (G_T, G_F, G_R and the reference models G_RT, G_RF, G_RR)
     are given as discrete-time state-space models: either a
     `control.StateSpace` object from python-control (with a sample time)
     or arrays (A, B, C, D) plus a sample time.
   - Model construction and conversion (transfer functions, ARX,
     continuous-time models, delays, minimal realizations) are left to
     other packages, e.g. python-control or casadi-models, so as not to
     duplicate them. The user's own choice of realization is used as
     given.
   - Exception: CARIMA models, because they come with a noise model.
     A constructor builds G_T and G_R = T/(AΔ) from the A, B and T
     polynomials.
   - Small helpers for the standard GlobPC disturbance and reference
     models are part of the package, since they are part of tuning:
     G_R = 1/Δ (DMC), (1 − c·q⁻¹)/Δ, 1/Δ², and first-order reference
     models set by a closed-loop time constant.

2. **Kalman filter tuning support.**
   - The user specifies where integrating (or ramp) disturbances act:
     on chosen inputs, states or outputs, with a diagonal Q entry for
     each and a diagonal R entry for each measured output.
   - The package augments the plant model, solves the DARE for the
     steady-state Kalman gain K and builds G_R = C(qI − A)⁻¹K + I, which
     gives the same output predictions as a Kalman filter on the
     augmented model (the filter's innovations form is y = G_T·u + G_R·e,
     which is the GlobPC structure with ξ = e).
   - G_R is realized with the state z = x̂ − x_T (the correction to the
     open-loop model state), so the state estimates x̂(k|k) = x_T + z are
     available for monitoring, and later for state constraints.
   - As implemented (1 Dec 2026): the Kalman filter runs directly in
     C_R as a state estimator on y_R = y − y_T − y_F, with predictions
     C·Aⁱ·x̂, instead of being converted to G_R. Its state is the same
     correction z, the two routes give the same predictions of y_R (and
     the same u when G_RR = 1), and G_R need not be biproper.
     `innovations_model` gives the equivalent G_R.
   - Since 3 Dec 2026, a G_R is also run as a state estimator
     (`stochastic_estimator`: state [x; ξ], with ξ(k) = D⁻¹(y_R − C x)
     and future ξ predicted as zero), so there is one regulation path:
     estimate, predict ŷ_R(k+1), …, ŷ_R(k+Hp) = Φ x̂(k|k), then filter
     through G_RR. G_RR is fed the filtered current value
     ŷ_R(k|k) = C x̂(k|k), not the measured y_R(k), so measurement noise
     removed by a Kalman filter doesn't reach it (for a G_R the two are
     equal). The predictions of y_R are always available (needed
     for output limits and useful for monitoring), and G_RR need not be
     biproper. Tested against the course's predictor of −G_RR·G_R
     (`stoch_pred_mats`), which is kept for reference.

3. **One joint QP for the three controllers.**
   - Decision variables ū_T, ū_F, ū_R; cost J_T + J_F + J_R, each with
     its own horizons, weights and reference model; constraints on the
     total u = u_T + u_F + u_R.
   - Each controller can be included or left out, and controllers can
     share tuning (merged into one controller with the summed
     reference).
   - When no constraint is active, the solution equals the closed-form
     unconstrained GlobPC solution. That solution is also available
     directly, for speed and as a test.

4. **QP solver.** QP matrices are built in NumPy (condensed, dense) and
   solved through `qpsolvers`, with DAQP as the default backend.
   CasADi is a possible later backend, e.g. for nonlinear economic costs.

5. **Dependencies:** NumPy, SciPy (DARE, linear algebra), python-control
   (model objects), qpsolvers + daqp, pandas and matplotlib (simulation
   results and plots).

## Python design

1. **Pure functions for the calculations, classes for the
   infrastructure.** The core calculations (prediction matrices,
   predictors, control laws, the controller step) are pure functions of
   NumPy arrays in their own modules, with no classes and no hidden
   state, e.g. `u, new_state = globpc_step(config, state, y, d, w)`. This
   makes them easy to test and to re-implement later in JAX (or CasADi).
   Operations that a framework might replace are passed as arguments with
   NumPy defaults, e.g. `def f(A, b, solve=np.linalg.solve)`.

2. **A few small classes that mirror the diagram.**
   - `SubController`: tuning of one controller (H_P, H_C, Ψ, Λ and its
     reference model). Used for C_T, C_F and C_R; passing the same object
     to more than one slot means shared tuning.
   - `Constraints`: limits on u and Δu.
   - `GlobPC`: the whole controller (G_T, G_F, G_R, the sub-controllers,
     constraints, operating points, scaling). Holds the precomputed
     matrices and the current state, and calls the pure functions.
   - `GlobPCState`: everything that changes from one step to the next
     (states of the internal models and predictors, u(k−1)).
   Configuration classes are frozen dataclasses, validated in
   `__post_init__`. No attrs or pydantic.

3. **Everything is given at construction.** The constructor validates the
   configuration and precomputes the matrices. Variations are made with
   `dataclasses.replace` and a rebuild. Exception: limit values, which
   only enter the right-hand side of the QP, can be changed at run time
   (operators change limits online).

4. **Explicit methods, split as in ModelPredictiveControl.jl.**
   - `compute(y, d, w, w_bar=None, d_bar=None) → u`: solve for u(k).
   - `update(u_applied, d)`: advance the internal models with the input
     actually applied to the plant (after clipping or overrides).
   - `step(y, d, w)`: both, with u_applied = u, for simulation.
   No `__call__` (a step changes the controller's state, which a call
   hides) and no `__getitem__` (unless arrays of controllers are ever
   needed).

5. **python-control at the interface only.** Models are given as
   `control.StateSpace` objects or arrays and converted to plain arrays
   (`SSArrays`); nothing in the inner loop depends on python-control. No
   subclassing of python-control classes. A later adapter could wrap a
   controller as a python-control system for `interconnect` simulations.

6. **Array conventions.**
   - Signals are 1-D arrays, e.g. `y.shape == (ny,)`. NumPy 1-D arrays
     are neither row nor column vectors.
   - Model matrices are 2-D arrays, even for SISO models.
   - Stacked horizon vectors are 1-D and time-major, e.g.
     `[y(k+1), y(k+2), ..., y(k+Hp)]` with each y of length ny, as in
     `pred_mats`.
   - Weights can be given as a vector (the diagonal) or a matrix.

7. **Names.** The mathematics follows the course notation
   (NOTATION.md). User-facing options use names familiar from MATLAB
   and ModelPredictiveControl.jl (`Hp`, `Hc`, `umin`, `umax`, `dumax`,
   `u_op`), without aiming for API compatibility.

8. **Operating points and scaling at the boundary only.** Internally,
   everything is in scaled deviation variables.

9. **Saving and restoring.** `to_dict()`/`from_dict()` for the
   configuration (savable as JSON, YAML or `.npz`); `GlobPCState`
   saved separately so a controller can be restarted without a bump.
   Not pickle as the main format.

10. **Real-time use and export (later phases).** Precomputed matrices,
    warm-started QP, run-time limit changes, a QP-failure fallback,
    holding the last good measurement. Unconstrained GlobPC is a linear
    time-invariant controller and can be exported as a state-space model
    to run anywhere; the constrained controller can be exported as its
    matrices plus a small NumPy + QP runtime.

11. **Style.** Type hints, Google-style docstrings, ruff with 79-character
    lines. Python >= 3.10.

## Features

Status: done [x], partly done [~] (with what is missing), or not
started [ ].

### Phase 1: core (MIMO shapes throughout, tested on SISO first)

- [x] Model input: `control.StateSpace` or (A, B, C, D) arrays; checks on
  dimensions, sample times and stability of G_T.
- [x] Prediction matrices: E, F (from `pred_mats.m`); M_T, N_T and M_F,
  N_F (reference predictors); K_R, L_R (stochastic predictor).
- [x] Sub-controllers C_T, C_F, C_R, each with H_P, H_C, Ψ, Λ and its
  reference model; unconstrained solution (course §4.4–4.5). Ψ and Λ
  can also vary along the horizons (per-step weights).
- [x] `GlobPC` class holding the internal models and the copies of G_T,
  with `compute`, `update` and `step`.
- [x] Optional lookahead: future setpoints w̄ and future measured
  disturbances d̄. Without them, they are held constant.
- [x] Operating points u_op, y_op, d_op (deviation variables internally).
- [x] Scaling of all MVs, measured disturbances and outputs by scale
  factors (spans), like the scale factors in MATLAB's `mpc` objects, so
  weights are given on normalized variables.
- [x] Simulation harness: plant separate from the controller's model
  (for model mismatch), measurement noise, disturbance scenarios;
  results as pandas DataFrames; `make_io_plots` following the plotting
  conventions.
- [ ] `as_lti()`: the unconstrained controller as one LTI state-space
  system, for speed, export and analysis (closed-loop poles).

### Phase 2: disturbance models and Kalman filtering

- [~] Direct G_R forms: any biproper G_R can be given as a custom
  state-space model, and `integrators()` gives 1/Δ (DMC, the default).
  It runs as a state estimator (`stochastic_estimator`, see design
  decision 2), so the reference model G_RR need not be biproper. Missing:
  helpers for the filtered step (1 − c·q⁻¹)/Δ, the ramp 1/Δ², and the
  T-filter with the CARIMA constructor.
- [x] Kalman route, implemented as a state estimator in C_R rather than
  as a structured G_R (see design decision 2):
  `disturbance_model` (integrated disturbances at chosen inputs and
  outputs, warning if fewer than the measured outputs),
  `kalman_filter` (Q and R as scalars, variances or matrices; DARE;
  detectability check), `GlobPC(..., estimator=...)`, and
  `innovations_model` for the equivalent G_R. Missing: disturbances on
  states, and ramp (double-integrated) disturbances.
- [~] State estimates x̂(k|k): available as x_T(k) plus the first n_T
  states of `StepInfo.x_R`, tested. The predicted effect of the
  unmeasured disturbances over the horizon, ŷ_R(k+i|k), is in
  `StepInfo.y_R_pred`. Missing: x̂ and its predicted trajectory as
  direct controller outputs (e.g. `GlobPC.x_hat`), and in the
  simulation results.

### Phase 3: constraints and economic terms

- [x] Joint QP with bounds on u and on Δu, over a chosen constraint
  horizon Hu (`Constraints`, module `constraints`). Each controller's
  cost is ½(U_i − U_i*)' G_i (U_i − U_i*), so the QP reuses the
  unconstrained solutions U_i* and Hessians G_i; the Hessian
  blockdiag(ρ_i G_i) and the constraint matrix are precomputed. The QP
  is solved only when the unconstrained solution violates a limit.
  Solver: DAQP through qpsolvers (any qpsolvers backend can be chosen).
  The course's constrained GlobPC (§4.6) is the special case with the
  same horizons and weights for all three controllers, i.e. one cost
  with the error R_T − (Y_T − R_R − R_F).
- [~] Shared-tuning option: passing the same `SubController` to more
  than one slot works in the unconstrained controller (tested by
  superposition) and in the joint QP (identical blocks give the same
  total u as one merged controller). Merging them, to make the QP
  smaller, is still to do.
- [x] Priority weights between J_T, J_F and J_R
  (`SubController.priority`), which matter only when a constraint is
  active (unconstrained, scaling one criterion has no effect; with an
  active constraint, the relative scales decide which objective gives
  way).
- [ ] Limits that change at run time (only the right-hand side of the
  QP changes; at present the limits are fixed when the controller is
  built). New limits that exclude the current u are rejected, as for
  manual-to-automatic switching (see future phases).
- [ ] Economic terms that keep the problem a QP: a linear cost on one or
  more MVs (e.g. energy use) and quadratic MV targets (u − u_target).
  Note: with a square plant and all outputs at setpoints, a cost on u
  only trades against tracking (giving an offset); it is useful when
  there are spare degrees of freedom (more MVs than outputs, or outputs
  allowed to float within limits).
- [~] Feasibility by design: invalid limits are rejected when the
  controller is built (u_min > u_max, du_min > 0, du_max < 0, u_op
  outside the limits), so holding u at u(k−1) always satisfies the
  limits and the QP is always feasible. u(k−1) outside the limits on u
  (an anomaly, e.g. an operator override) raises an error in `compute`,
  and an applied u outside them is rejected by `update` without
  changing the state. If the solver fails numerically, u is clipped
  with a warning. `StepInfo.qp_status` reports "inactive", "qp" or
  "clipped". Missing: warm start.

### Phase 4: tuning and assembly aids

- [~] Reference models from intuitive parameters (closed-loop time
  constant per output, or "as fast as possible"). Reference models can
  be given as any state-space model; no helper yet.
- [ ] Tuning of the disturbance model by "disturbance channels" and
  noise ratios rather than covariances (as in Froisy, 2006).
- [ ] Diagnostics: nominal closed-loop responses to setpoint, measured
  disturbance and unmeasured disturbance steps; unconstrained
  closed-loop poles (stability check); a printed summary of the
  assembled structure.

### Phase 5: output and state constraints

- [ ] Limits on the predicted outputs. Like Δu, these are linear in the
  decision variables (Y = E x + F U), so the problem stays a QP. They
  apply to the total predicted output, G_T driven by the total u plus
  the predicted disturbance effects ŷ_F(k+i) and ŷ_R(k+i), before the
  reference models. ŷ_R(k+i) = Φ x̂(k|k) is already computed in C_R
  (design decision 2); ŷ_F(k+i) needs a prediction from G_F alone with
  the future d (C_F's prediction includes −1 and G_RF).
- [ ] Soft constraints with slack variables, so the QP stays feasible.
- [ ] State constraints using the estimated states x̂ (phase 2).

### Future phases

- [ ] Manual mode with bumpless transfer (initializing from u_man), and
  feeding back the applied u rather than the computed u after operator
  overrides. Applied-u feedback after clipping is done
  (`update(u_applied)`). A request to switch to automatic with u
  outside the limits on u is rejected: the controller stays in manual
  and raises an error.
- [ ] Nonlinear economic cost functions (would need an NLP solver, e.g.
  via CasADi).
- [ ] Zone control and ranked output priorities.
- [ ] Measurement noise on the measured disturbance, d_m = d + noise.
  Now d(k) is treated as exact: it drives G_F and C_F directly, so noise
  on d_m passes through C_F into u (amplified when G_RF is fast or the
  feedforward has lead) and through y_F into y_R. Two options:
  1. Filter d_m (e.g. a low-pass filter) before it is used. Simple and
     keeps the GlobPC structure, at the cost of slower feedforward.
  2. Estimate d with the Kalman filter: add d (and the states of G_F) to
     the estimator's model, with d_m as an extra measurement, so d is
     estimated from both d_m and y, and C_F uses the estimate. More
     powerful, but G_F no longer runs open loop on the measured d, so
     feedforward and regulation become partly coupled.
- [ ] Possible enhancement (not decided): Kalman filter in prediction
  form, so the control decision can start before the measurement
  arrives. Now `compute()` corrects the estimate with y(k) (filtering
  form, gain K) and then optimizes, which assumes the computation time
  is negligible. Instead, the controller would predict x̂(k|k−1) at the
  end of step k−1, solve for u(k) during the sample interval and apply
  it exactly at time k, then correct with y(k) for the next step (gain
  of the prediction form, K_p = A K). The cost is a one-sample delay in
  the feedback from y; only C_R is affected, since C_T and C_F don't use
  y (C_F still needs d(k), unless it is predicted too).
- [ ] Integrating processes (e.g. levels and inventories), the
  borderline case of the stable-plant restriction (see Out of scope):
  ramp disturbance models (the G_R helper for 1/Δ² and ramp
  disturbances in `disturbance_model`, both listed in Phase 2); a
  warning that distinguishes integrating from unstable G_T (now both
  give "G_T is not stable"); periodic realignment of the drifting
  internal signals (x_T and the disturbance estimate grow in opposite
  directions under a persistent load); validated with the inventory
  example (Testing).
- [ ] Saving and restoring (`to_dict()`/`from_dict()`, design
  decision 9).

### Documentation

- [ ] Diagram of the Kalman filter disturbance predictor (Bill to
  draw), to go in NOTATION.md beside the bias update and inverted
  stochastic model diagrams ("Diagram to come").

## Out of scope

- Model construction and conversion (transfer functions, ARX,
  continuous time, delays): use python-control or casadi-models.
- Nonlinear models and nonlinear MPC; adaptive or gain-scheduled models.
- Unstable plants; integrating plants only through ramp disturbance
  models, with a warning if G_T is not stable. The reason is GlobPC's
  structure, not MPC or the state estimator. Feedforward and regulation
  targets are the open-loop effects of the disturbances (y_F, and y_R
  with r_R = −G_RR y_R), and for an unstable plant these grow without
  bound even when y is bounded. A Kalman filter's estimation error is
  stable (A − LC), but x_T and its correction δx̂ each still grow; only
  their sum is right. The copies of G_T inside C_T, C_F and C_R are not
  the problem, since each is in a loop with its own controller.
  Integrating plants are the borderline case: the open-loop effects grow
  linearly, a ramp disturbance model removes the offset, but y_T and y_R
  drift in opposite directions and long runs would need realignment.
  Remedy for unstable plants: pre-stabilize, with an inner loop (e.g. a
  level controller manipulating the flow, with GlobPC manipulating its
  setpoint) or with u = −Kx + v inside the controller, optimizing v.
  Muske and Rawlings (1993) handle unstable plants with an observer and
  a terminal equality constraint on the unstable modes.
- System identification.
- A separate steady-state target optimization layer (LP or RTO).
- Time-varying Kalman filter, multi-rate sampling, missing measurements.
- Terminal constraints and other stability guarantees.
- GUI, code generation, plant communication drivers (real-time use is
  through the `step()` API).

## Testing

- [x] Prediction matrices against `pred_mats.m` and the course's
  `calcef.m`, with reference values generated in Octave
  (`tests/octave/`). Stochastic predictor against `calcgh.m`.
- [ ] Reference simulations from the course's GlobPC functions
  (`controller.m`, `detpred.m`, `stopred.m`, `calcgh.m`, `multv.m`, not
  committed), run in Octave in a loop that replaces the Simulink
  diagram.
- [x] Superposition: three controllers with shared tuning give the same
  moves as one controller with the summed reference.
- [~] DMC equivalence: GlobPC with G_R = 1/Δ reproduces the dmc-1980
  furnace cases (in the dmc-1980 repository, dmc-vs-globpc-furnace.ipynb
  and its tests; not in this package's tests).
- [x] Kalman equivalence: GlobPC with a state estimator gives the same u
  as GlobPC with the equivalent G_R in innovations form; the Kalman
  gain matches python-control's `dlqe`.
- [ ] Rossiter's GPC with a T-filter (Octave): unconstrained cross-check
  of the CARIMA constructor.
- [ ] Inventory example (integrating plant): replicate the
  production-inventory simulations of Schwartz and Rivera (2010), "A
  process control approach to tactical inventory management in
  production-inventory systems", *Int. J. Production Economics* 125,
  111–124. Plant y = K e^{−θs}/s · u − e^{−θ_F s}/s · d_F − 1/s · d_U
  (net stock, factory starts, forecast and unforecast demand), with
  K = 0.95, θ = 3 days, θ_F = 5 days, daily samples. Their
  three-degree-of-freedom IMC structure (Fig. 4) maps one-to-one onto
  GlobPC (q_r, q_F, q_d ↔ C_T, C_F, C_R; p̃, p̃_d ↔ G_T, G_F). Cases to
  compare with their figures:
  - Fig. 5 (feedback only) and Fig. 6 (with the demand forecast as a
    measured disturbance, `d_future`): setpoint step, forecast demand
    step, then stochastic unforecast demand.
  - Figs. 9 and 10: their MPC with anticipation and constraints
    (Q_e = 1, Q_Δu = 5, p = 10, m = 5).
  - Bias update (G_R = 1/Δ) against a ramp disturbance model. A step in
    d_U is a ramp at the integrating output, so the bias update should
    leave an offset; their q_d uses a Type-2 filter for the same reason.
  Also illustrates why GlobPC accepts integrating plants only with ramp
  disturbance models (see Out of scope).
  - Cascade variant: an inner replenishment rule (order-up-to, or the
    smoothing rule of Dejonckheere et al. that the paper compares
    against in Fig. 11), i.e. a proportional level controller on the
    inventory, with GlobPC manipulating its setpoint. GlobPC then sees a
    stable plant. Compare with GlobPC manipulating factory starts
    directly; the factory starts limits become output constraints
    (Phase 5).
  The three-degree-of-freedom
  IMC system was previously simulated in Simulink with Rivera's model
  (not in this repository, and with different parameters from the
  paper: θ = 10, θ_F = 20); it can be rerun with the paper's values to
  give reference responses.
- [x] Constraints (phase 3, `tests/test_constraints.py`): limits on u
  and Δu respected; solution equal to the unconstrained one while no
  limit is active; DAQP and quadprog agree; priority weights decide
  which controller gives way; limits in engineering units; fallback
  when the limits conflict. Missing: comparison with the course's
  constrained GlobPC (§4.6) in Octave.
- [~] Models built from different origins with python-control, to check
  the package doesn't depend on a particular realization: transfer
  functions are tested in model input; no closed-loop comparison yet.

## Repository layout

```text
pyglobpc/
├── PLAN.md
├── README.md
├── NOTATION.md          course ↔ diagram ↔ 2000 paper ↔ code names
├── pyproject.toml
├── images/              Bill's diagrams
├── src/globpc/          the package
├── tests/
├── notebooks/           examples, e.g. furnace DMC vs GlobPC
└── matlab/, *.m         course code, reference only (not committed)
```
