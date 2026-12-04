# Notation

The package follows the notation of the course notes (Desbiens et al.,
*Model-Based Predictive Control: A General Framework*, Université Laval,
2016, updated 2020) and Bill Tubbs's diagram:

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

## Predictions and cost

| Course | Code | Meaning | Course section |
|---|---|---|---|
| E, F | `E`, `F` | Output prediction, **Y** = E x(k) + F ū | 4.3.2 |
| M_T, N_T | `M_T`, `N_T` | Tracking reference prediction, **R**_T = M_T x_RT + N_T w̄_T | 4.3.3 |
| M_F, N_F | `M_F`, `N_F` | Feedforward reference prediction, **R**_F = M_F x_RF + N_F d̄ | 4.3.4 |
| K_R, L_R | `K_R`, `L_R` | Stochastic predictor, **R**_R = K_R x_RR + L_R r_R(k) | 4.3.5 |
| Φ | `Phi` | Predictions of y_R, Ŷ_R = Φ x̂(k\|k), filtered by G_RR to give **R**_R (replaces K_R, L_R in the code, same result) | |
| H_P, H_C | `Hp`, `Hc` (per controller: `Hp_T`, `Hc_T`, ...) | Prediction and control horizons | 4 |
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
