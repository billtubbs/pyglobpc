# GlobPC package — development plan

A Python package implementing Global Predictive Control (GlobPC), the
model-based predictive control framework developed by André Desbiens and
co-workers at Université Laval. It is for both real-time control and
offline simulation and testing, and follows the notation of the 2016
course notes (*Model-Based Predictive Control: A General Framework*) and
the diagram in [images/globpc_diagram.svg](images/globpc_diagram.svg).

Status: draft plan, 29 November 2026.

Progress:

- 29 Nov 2026: package skeleton (`pyproject.toml`, `src/globpc/`),
  `NOTATION.md`, model input (`models.py`) and prediction matrices
  E, F (`prediction.py`), with tests against Octave runs of
  `pred_mats.m` and against simulations (40 tests passing).
  Next: reference predictors (M_T, N_T, M_F, N_F), stochastic
  predictor (K_R, L_R), then the unconstrained sub-controllers.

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
     augmented model (knowledge base, DO-6.8).
   - G_R is realized with the state z = x̂ − x_T (the correction to the
     open-loop model state), so the state estimates x̂(k|k) = x_T + z are
     available for monitoring, and later for state constraints.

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

## Features

### Phase 1: core (MIMO shapes throughout, tested on SISO first)

- Model input: `control.StateSpace` or (A, B, C, D) arrays; checks on
  dimensions, sample times and stability of G_T.
- Prediction matrices: E, F (from `pred_mats.m`); M_T, N_T and M_F, N_F
  (reference predictors); K_R, L_R (stochastic predictor).
- Sub-controllers C_T, C_F, C_R, each with H_P, H_C, Ψ, Λ and its
  reference model; unconstrained solution.
- `GlobPC` class holding the internal models and the copies of G_T, with
  `step(y, d, w) → u`.
- Optional lookahead: future setpoints w̄ and future measured
  disturbances d̄. Without them, they are held constant.
- Operating points u_op, y_op, d_op (deviation variables internally).
- Scaling of all MVs, measured disturbances and outputs by scale factors
  (spans), like the scale factors in MATLAB's `mpc` objects, so weights
  are given on normalized variables.
- Simulation harness: plant separate from the controller's model (for
  model mismatch), measurement noise, disturbance scenarios; results as
  pandas DataFrames; `make_io_plots` following the plotting conventions.

### Phase 2: disturbance models and Kalman filtering

- Direct G_R forms: 1/Δ, filtered step, ramp, T-filter (CARIMA), custom
  state space.
- Kalman route: disturbance locations, diagonal Q and R, DARE, the
  structured realization of G_R.
- State estimates x̂(k|k) as a controller output, for monitoring.

### Phase 3: constraints and economic terms

- Joint QP with bounds on u and on Δu (Δu is linear in the decision
  variables, so this costs little), over a chosen constraint horizon.
- Shared-tuning option.
- Priority weights between J_T, J_F and J_R, which matter only when a
  constraint is active (knowledge base, DO-7.8).
- Economic terms that keep the problem a QP: a linear cost on one or more
  MVs (e.g. energy use) and quadratic MV targets (u − u_target).
  Note: with a square plant and all outputs at setpoints, a cost on u
  only trades against tracking (giving an offset); it is useful when
  there are spare degrees of freedom (more MVs than outputs, or outputs
  allowed to float within limits).
- Warm start; infeasibility detection and a fallback.

### Phase 4: tuning and assembly aids

- Reference models from intuitive parameters (closed-loop time constant
  per output, or "as fast as possible").
- Diagnostics: nominal closed-loop responses to setpoint, measured
  disturbance and unmeasured disturbance steps; unconstrained closed-loop
  poles (stability check); a printed summary of the assembled structure.

### Phase 5: output and state constraints

- Soft constraints with slack variables, so the QP stays feasible.
- State constraints using the predicted x̂ from the structured G_R.

### Future phases

- Manual mode with bumpless transfer (initializing from u_man), and
  feeding back the applied u rather than the computed u after operator
  overrides. Applied-u feedback after clipping is needed from phase 3.
- Nonlinear economic cost functions (would need an NLP solver, e.g. via
  CasADi).
- Zone control and ranked output priorities.

## Out of scope

- Model construction and conversion (transfer functions, ARX,
  continuous time, delays): use python-control or casadi-models.
- Nonlinear models and nonlinear MPC; adaptive or gain-scheduled models.
- Unstable plants; integrating plants only through ramp disturbance
  models, with a warning if G_T is not stable.
- System identification.
- A separate steady-state target optimization layer (LP or RTO).
- Time-varying Kalman filter, multi-rate sampling, missing measurements.
- Terminal constraints and other stability guarantees.
- GUI, code generation, plant communication drivers (real-time use is
  through the `step()` API).

## Testing

- Prediction matrices against the cases in `test_pred_funcs.m`, with
  reference values generated in Octave (the control package is
  installed). The course's GlobPC algorithm files are MATLAB P-code
  (`.p`), which Octave can't run, so reference results from the original
  GlobPC code need MATLAB.
- Unconstrained QP solution equals the closed-form solution.
- Superposition: three controllers with shared tuning give the same
  moves as one controller with the summed reference.
- DMC equivalence: GlobPC with G_R = 1/Δ reproduces the dmc-1980
  furnace cases.
- Kalman equivalence: a state-space MPC with an augmented Kalman filter
  gives the same u as GlobPC with the G_R derived from it.
- Rossiter's GPC with a T-filter (Octave): unconstrained cross-check of
  the CARIMA constructor.
- Constraints respected; solution unchanged while no constraint is
  active.
- Models built from different origins (transfer functions, ARX,
  discretized continuous-time models) with python-control, to check the
  package doesn't depend on a particular realization.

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
