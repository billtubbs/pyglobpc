# Notation

The package follows the notation of the course notes (Desbiens et al.,
*Model-Based Predictive Control: A General Framework*, Université Laval,
2016, updated 2020) and Bill Tubbs's diagram, adapted from Figure 3.9 of
the course notes:

![GlobPC functional diagram](images/globpc_diagram.svg)

Greek letters and subscripts are written out in code. Symbols marked
*(verify)* have not yet been checked against the course notes.

## Signals

| Course | Code | Meaning |
|---|---|---|
| u | `u` | Control action (manipulated variables), u = u_T + u_F + u_R |
| u_T, u_F, u_R | `u_T`, `u_F`, `u_R` | Control actions of the tracking, feedforward and regulation controllers |
| y | `y` | Process output (the measurement y_m = y + noise is what the controller receives; the code's `y` is the measurement) |
| d | `d` | Measured disturbance (its measurement d_m is exact in the current code) |
| p | | Unmeasured disturbance, a physical signal entering the process anywhere |
| ξ | `xi` | White noise, the input to G_R: a modelling construct inside the controller, not a physical signal |
| w_T | `w_T` | Setpoint for y to track, current and future, w_T(k+i) |
| w_F, w_R | `w_F`, `w_R` | Setpoints of C_F and C_R, to cancel the predicted effects: w_F = −ŷ_F, w_R = −ŷ_R(k\|k), the filtered estimate of y_R (equal to y_R for a G_R) |
| r_T, r_F, r_R | `r_T`, `r_F`, `r_R` | Reference trajectories (outputs of G_RT, G_RF, G_RR): for y, and to cancel ŷ_F and ŷ_R |
| y_T, y_F | `y_T`, `y_F` | Effects of u (output of G_T) and of d (output of G_F) on y |
| y_R | `y_R` | Unexplained part of the output, y_R = y − y_T − y_F: the current effect of p on y, with measurement noise and model error |
| ŷ_F(k+i\|k), ŷ_R(k+i\|k) | –, `y_R_pred` | Predicted effects of d and p on y over the horizon; ŷ_R(k\|k) is the filtered current value. ŷ_F isn't formed explicitly: C_F predicts r_F from d̄ directly (M_F, N_F) |
| x̂(k\|k) | `x_R` (in `StepInfo`) | Current estimate of the estimator's states, given the measurements up to time k (now only the states of G_R or the regulation estimator) |
| y_M | `y_M` | Total model output *(verify)* |
| y_T-T, y_T-F, y_T-R | `y_TT`, `y_TF`, `y_TR` | Predicted effects of u_T, u_F and u_R on the output (outputs of the copy of G_T inside each controller) |
| u_op, y_op, d_op | `u_op`, `y_op`, `d_op` | Operating points |
| u_man | `u_man` | Manual control action |

Stacked future values over a horizon have a bar in the course and the
suffix `_bar` in code, e.g. ū_T → `u_bar_T`, w̄_T → `w_bar_T`,
d̄ → `d_bar`.

## Models and controllers

| Course | Code | Meaning |
|---|---|---|
| G_T | `G_T` | Process model, u → y |
| G_F | `G_F` | Measured disturbance model, d → y |
| G_R | `G_R` | Model of the effect of p on y: a stochastic model, ξ → y_R |
| G_RT, G_RF, G_RR | `G_RT`, `G_RF`, `G_RR` | Reference models for tracking, feedforward and regulation |
| C_T, C_F, C_R | `C_T`, `C_F`, `C_R` | Tracking, feedforward and regulation controllers |
| x_RT, x_RF | `x_RT`, `x_RF` | States of the tracking and feedforward reference predictors |
| x_RR | `x_RR` | State of the regulation estimator, x̂(k\|k−1) (in the course, of the stochastic predictor of −G_RR G_R) |

## Predictions

The disturbance predictor in the diagram above produces the predicted effects
of the disturbances, ŷ_F(k+i|k) and ŷ_R(k+i|k), for i = 0, 1, ...,
H_P. In both of the options below, y_R(k) is the part of the measured
output that the models G_T and G_F don't explain, and d is held at its
current value over the horizon (known future values can be given
instead, with `d_future`). They differ in how y_R(k) is extrapolated.

**Bias update** (the default, as in DMC): the current y_R(k) is held
over the horizon. This is the case G_R = 1/(1 − q⁻¹), an integrator.

![Bias update disturbance predictor](images/bias_update.svg)

**Inverted stochastic disturbance model** (`G_R`, the stochastic
predictor of the course): G_R⁻¹ reconstructs the white noise ξ̂(k) from
y_R(k), and ŷ_R is the free response of G_R, with ξ(k+i) = 0 for i ≥ 1.

![Inverted stochastic disturbance model predictor](images/inverted_stochastic.svg)

**Kalman filter** (`estimator`, e.g. from `kalman_filter` and
`disturbance_model`): a model of the disturbances, such as random walks
at the inputs or outputs of G_T, with white process noise and
measurement noise. At each step the filter corrects its prediction of
the state with the new y_R(k), x̂(k|k) = x̂(k|k−1) + L (y_R(k) −
C x̂(k|k−1)), with the gain L set by the noise covariances Q and R, and
ŷ_R(k+i|k) = Φ x̂(k|k). Unlike the inverted model, it doesn't take
y_R(k) as exact, so it filters out measurement noise. (The inverted
model is the special case L = [0; D⁻¹], which trusts y_R(k) completely.)
Diagram to come.

| Course | Code | Meaning | Course section |
|---|---|---|---|
| E, F | `E`, `F` | Output prediction, **Y** = E x(k) + F ū | 4.3.2 |
| M_T, N_T | `M_T`, `N_T` | Tracking reference prediction, **R**_T = M_T x_RT + N_T w̄_T | 4.3.3 |
| M_F, N_F | `M_F`, `N_F` | Feedforward reference prediction, **R**_F = M_F x_RF + N_F d̄ | 4.3.4 |
| K_R, L_R | `K_R`, `L_R` | Stochastic predictor, **R**_R = K_R x_RR + L_R r_R(k) | 4.3.5 |
| Φ | `Phi` | Predictions of y_R, Ŷ_R = Φ x̂(k\|k), filtered by G_RR to give **R**_R (replaces K_R, L_R in the code, same result for a G_R) | |
| H_P | `Hp` (per controller: `Hp_T`, ...) | Prediction horizon | 4 |

## Cost

| Course | Code | Meaning | Course section |
|---|---|---|---|
| H_C | `Hc` (per controller: `Hc_T`, ...) | Control horizon | 4 |
| Ψ | `Psi` | Output weighting matrix | 4 |
| Λ | `Lam` | Control weighting matrix | 4 |
| P, Q | `P`, `Q` | Matrices of the control weighting term (Pū − Q u(k−1)) | 4 |

## Equivalents in the 2000 paper

Desbiens, Hodouin and Plamondon (2000) use a different notation. The
main differences:

| 2000 paper | Course / code |
|---|---|
| G̃ (model inside the controller) | G_T |
| G_v (measured disturbance model) | G_F |
| G_ξ (unmeasured disturbance model) | G_R |
| G_T, G_F, G_R (reference models) | G_RT, G_RF, G_RR |
| Q (weighting filter on u) | Δ |

In the paper G_T and G_R are reference models; in the course and the
code they are the process and disturbance models.
