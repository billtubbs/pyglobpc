# Notation

The package follows the notation of the course notes (Desbiens et al.,
*Model-Based Predictive Control: A General Framework*, Université Laval,
2016, updated 2020) and Bill Tubbs's diagram, adapted from Figure 3.9 of
the course notes:

![GlobPC functional diagram](images/globpc_diagram.svg)

The equations that use these symbols are in [EQUATIONS.md](EQUATIONS.md).

In the tables, the Symbol column gives the mathematical symbol and the
Code column the Python name. Greek letters and subscripts are written
out in code. Symbols are those of the course notes unless marked
*(pyglobpc)*, for symbols the course doesn't have or uses differently.
Symbols marked *(verify)* have not yet been checked against the course
notes.

## Signals

| Symbol | Code | Meaning |
| --- | --- | --- |
| $u$ | `u` | Control action (manipulated variables), $u = u_T + u_F + u_R$ |
| $u_T$, $u_F$, $u_R$ | `u_T`, `u_F`, `u_R` | Control actions of the tracking, feedforward and regulation controllers |
| $y$ | `y` | Process output (the measurement $y_m = y$ + noise is what the controller receives; the code's `y` is the measurement) |
| $d$ | `d` | Measured disturbance (its measurement $d_m$ is exact in the current code) |
| $p$ | | Unmeasured disturbance, a physical signal entering the process anywhere |
| $\xi$ | `xi` | White noise, the input to $G_R$: a modelling construct inside the controller, not a physical signal |
| $w_T$ | `w_T` | Setpoint for $y$ to track, current and future, $w_T(k+i)$ |
| $w_F$, $w_R$ | `w_F`, `w_R` | Setpoints of $C_F$ and $C_R$, to cancel the predicted effects: $w_F = -\hat{y}_F$, $w_R = -\hat{y}_R(k \vert k)$, the filtered estimate of $y_R$ (equal to $y_R$ for a $G_R$) |
| $r_T$, $r_F$, $r_R$ | `r_T`, `r_F`, `r_R` | Reference trajectories (outputs of $G_{RT}$, $G_{RF}$, $G_{RR}$): for $y$, and to cancel $\hat{y}_F$ and $\hat{y}_R$ |
| $y_T$, $y_F$ | `y_T`, `y_F` | Effects of $u$ (output of $G_T$) and of $d$ (output of $G_F$) on $y$ |
| $y_R$ | `y_R` | Unexplained part of the output, $y_R = y - y_T - y_F$: the current effect of $p$ on $y$, with measurement noise and model error |
| $\hat{y}_F(k+i \vert k)$, $\hat{y}_R(k+i \vert k)$ | –, `y_R_pred` | Predicted effects of $d$ and $p$ on $y$ over the horizon; $\hat{y}_R(k \vert k)$ is the filtered current value. $\hat{y}_F$ isn't formed explicitly: $C_F$ predicts $r_F$ from $\bar{d}$ directly ($M_F$, $N_F$) |
| $\hat{\xi}(k)$ | | Reconstructed white noise, $\hat{\xi}(k) = D_\xi^{-1}(y_R(k) - C_\xi x(k))$, in the inverted stochastic disturbance model |
| $y_{T\text{-}T}$, $y_{T\text{-}F}$, $y_{T\text{-}R}$ | `y_TT`, `y_TF`, `y_TR` | Predicted effects of $u_T$, $u_F$ and $u_R$ on the output (outputs of the copy of $G_T$ inside each controller) |
| $u_{op}$, $y_{op}$, $d_{op}$ | `u_op`, `y_op`, `d_op` | Operating points |
| $u_{scale}$, $y_{scale}$, $d_{scale}$ | `u_scale`, `y_scale`, `d_scale` | Scale factors: all signals are scaled deviations, e.g. $(y - y_{op}) / y_{scale}$ *(pyglobpc)* |
| $u_{man}$ | | Manual control action (manual mode not implemented yet; see PLAN.md) |
| $v$, $e$ | | Process noise and measurement noise of a Kalman filter's disturbance model *(pyglobpc)* |
| $p_{in}$, $p_{out}$ | | Random-walk disturbances at chosen inputs and outputs of $G_T$, the states added by `disturbance_model` *(pyglobpc)* |

Stacked future values over a horizon have a bar in the course, e.g.
$\bar{u}_T$, $\bar{w}_T$, $\bar{d}$, and stacked predictions are in
bold, e.g. $\mathbf{Y}$, $\mathbf{R}_T$. In code, stacked vectors have
capital letters, e.g. `U_T`, `R_T`, `W_R`.

## Models and controllers

| Symbol | Code | Meaning |
| --- | --- | --- |
| $G_T$ | `G_T` | Process model, $u \to y$ |
| $G_F$ | `G_F` | Measured disturbance model, $d \to y$ |
| $G_R$ | `G_R` | Model of the effect of $p$ on $y$: a stochastic model, $\xi \to y_R$ |
| $G_{RT}$, $G_{RF}$, $G_{RR}$ | `G_RT`, `G_RF`, `G_RR` | Reference models for tracking, feedforward and regulation |
| $C_T$, $C_F$, $C_R$ | `C_T`, `C_F`, `C_R` | Tracking, feedforward and regulation controllers |
| $A$, $B$, $C$ | `G_T.A`, `G_T.B`, `G_T.C` | State-space matrices of $G_T$ ($D = 0$: $G_T$ must be strictly proper) |
| $A_d$, $B_d$, $C_d$, $D_d$ | `G_F.A`, ... | State-space matrices of $G_F$ (subscript: its input, $d$) *(pyglobpc)* |
| $A_\xi$, $B_\xi$, $C_\xi$, $D_\xi$ | `G_R.A`, ... | State-space matrices of $G_R$ (subscript: its input, $\xi$) *(pyglobpc)* |
| $A_{RT}$, $B_{RT}$, $C_{RT}$, $D_{RT}$ | | State-space matrices of $G_{RT}$; likewise $A_{RF}$, ... for the series connection of $G_F$, $-1$ and $G_{RF}$, and $A_{RR}$, ... for $G_{RR}$ |
| $G_e$ | | The regulation estimator's model, whatever its design (e.g. an augmented model from `disturbance_model`), with state $x_e$ *(pyglobpc)* |
| $A_e$, $C_e$, $K$ | `est.A`, `est.C`, `est.K` | State matrix, output matrix and filter gain of the regulation estimator. $K$ is the gain of the filtering form, $\hat{x}_e(k \vert k) = \hat{x}_e(k \vert k-1) + K(\dots)$; the gain of the prediction form is $A_e K$ *(pyglobpc)* |
| $B_e$, $Q$, $R$, $P$ | `model.B`, `Q`, `R` (arguments of `kalman_filter`), `P` (local) | Process noise input matrix of the estimator's model (not part of `LinearEstimator`, which has no inputs), covariances of the process and measurement noise, and the steady-state covariance of the prediction error (the Riccati solution). In the Kalman filter only; not the increment matrices $P_i$, $Q_i$ or the reference predictions $\mathbf{R}_i$ *(pyglobpc)* |

## States

| Symbol | Code | Meaning |
| --- | --- | --- |
| $x_T$ | `x_T` | State of the process model $G_T$, driven by the applied $u$ (open loop). *(pyglobpc: in the course, $x_T$ is the state of the copy of $G_T$ inside $C_T$, here $x_{TT}$)* |
| $x_F$ | `x_F` | State of the measured disturbance model $G_F$. *(pyglobpc: in the course, $x_F$ is the state of the copy of $G_T$ inside $C_F$, here $x_{TF}$)* |
| $x_{TT}$, $x_{TF}$, $x_{TR}$ | `x_TT`, `x_TF`, `x_TR` | States of the copies of $G_T$ inside $C_T$, $C_F$ and $C_R$, driven by $u_T$, $u_F$ and $u_R$ (course: $x_T$, $x_F$, $x_R$) *(pyglobpc)* |
| $x_{RT}$, $x_{RF}$ | `x_RT`, `x_RF` | States of the tracking and feedforward reference predictors ($G_{RT}$; $G_F$, $-1$ and $G_{RF}$ in series) |
| $x_{GRR}$ | `x_GRR` | State of the reference model $G_{RR}$, driven by $w_R$ *(pyglobpc)* |
| $x_e$ | | State of the regulation estimator's model, whatever its design: $[x;\ \xi]$ for the inverted stochastic model, $[x_G;\ p_{in};\ p_{out}]$ for a `disturbance_model` *(pyglobpc)* |
| $\hat{x}_e(k \vert k)$ | `x_R` (in `StepInfo`) | Current estimate of the regulation estimator's states, given the measurements up to time $k$ |
| $\hat{x}_e(k \vert k-1)$, $x_{RR}$ | `x_RR` | Prediction of the estimator's states from the measurements up to $k-1$ (in the course, $x_{RR}$ is the state of the stochastic predictor of $-G_{RR} G_R$) |
| $x_G$ | | The estimator's own copy of the states of $G_T$ inside a `disturbance_model` (the function augments any model $G$; GlobPC passes $G_T$), driven by $p_{in}$ only, not by $u$; $x_T + \hat{x}_G(k \vert k)$ is a corrected estimate of the process states *(pyglobpc)* |

## Predictions

The disturbance predictor produces the predicted effects of the
disturbances over the horizon. pyglobpc has three options, described
with their equations in [EQUATIONS.md, section 3](EQUATIONS.md#3-disturbance-predictor):

**Bias update** (the default, as in DMC): the current $y_R(k)$ is held
over the horizon.

![Bias update disturbance predictor](images/bias_update.svg)

**Inverted stochastic disturbance model** (`G_R`, the course's
stochastic predictor): $G_R^{-1}$ reconstructs $\hat{\xi}(k)$ from
$y_R(k)$, and $\hat{y}_R$ is the free response of $G_R$.

![Inverted stochastic disturbance model predictor](images/inverted_stochastic.svg)

**Kalman filter** (`estimator`, e.g. from `kalman_filter` and
`disturbance_model`): filters $y_R(k)$ with a model of the disturbances
and of the measurement noise.

![Kalman filter disturbance predictor](images/state_estimator.svg)

| Symbol | Code | Meaning | Course section |
| --- | --- | --- | --- |
| $E$, $F$ | `E`, `F` | Output prediction, $\mathbf{Y} = E\,x(k) + F\,\bar{u}$; one pair per controller, $E_i$, $F_i$ | 4.3.2 |
| $M_T$, $N_T$ | `M_T`, `N_T` | Tracking reference prediction, $\mathbf{R}_T = M_T\,x_{RT} + N_T\,\bar{w}_T$ | 4.3.3 |
| $M_F$, $N_F$ | `M_F`, `N_F` | Feedforward reference prediction, $\mathbf{R}_F = M_F\,x_{RF} + N_F\,\bar{d}$ | 4.3.4 |
| $K_R$, $L_R$ | `K_R`, `L_R` | Stochastic predictor, $\mathbf{R}_R = K_R\,x_{RR} + L_R\,r_R(k)$ | 4.3.5 |
| $M_R$, $N_R$ | `R.M`, `R.N` | Regulation reference prediction, $\mathbf{R}_R = M_R\,x_{GRR} + N_R\,\bar{w}_R$, with $\bar{w}_R$ from the estimator (replaces $K_R$, $L_R$ in the code, same result for a $G_R$) *(pyglobpc)* | |
| $\Phi$ | `Phi` | Predictions of $y_R$, $\hat{\mathbf{Y}}_R = \Phi\,\hat{x}_e(k \vert k)$ *(pyglobpc)* | |
| $H_P$ | `Hp` (per controller: `Hp_T`, ...) | Prediction horizon; $H_{P,i}$ for controller $i$ | 4 |

## Cost

| Symbol | Code | Meaning | Course section |
| --- | --- | --- | --- |
| $J_T$, $J_F$, $J_R$ | | Criteria of the three controllers | 4.4 |
| $H_C$ | `Hc` (per controller: `Hc_T`, ...) | Control horizon; $H_{C,i}$ for controller $i$ | 4 |
| $\Psi$ | `Psi` | Output weighting matrix | 4 |
| $\Lambda$ | `Lam` | Control weighting matrix | 4 |
| $P$, $Q$ | `P`, `Q` | Matrices of the control increments, $P\bar{u} - Q\,u(k-1)$ | 4 |
| $H_T$, $H_F$, $H_R$ | `H` (in `law`) | Part of the error that doesn't depend on the moves, $H_i = \mathbf{R}_i - E_i\,x_{Ti}(k)$ | 4.4 |
| $G_i$ | `G` (in `SubParams`) | Hessian of a criterion, $F_i^\top \Psi_i F_i + P_i^\top \Lambda_i P_i$ (not a model) *(pyglobpc)* | |
| $K_{H,i}$, $K_{u,i}$ | `K_H`, `K_u` | Gains of the unconstrained control law, $\bar{u}_i^{*} = K_{H,i} H_i + K_{u,i}\,u_i(k-1)$ *(pyglobpc)* | |
| $\bar{u}_i^{*}$ | `U_T`, `U_F`, `U_R` | Unconstrained optimal moves of controller $i$ *(pyglobpc)* | |

## Constraints

| Symbol | Code | Meaning |
| --- | --- | --- |
| $u_{min}$, $u_{max}$ | `u_min`, `u_max` | Limits on the total control action $u$ |
| $\Delta u_{min}$, $\Delta u_{max}$ | `du_min`, `du_max` | Limits on the increments $u(k) - u(k-1)$ *(pyglobpc)* |
| $H_u$ | `Hu` | Constraint horizon *(pyglobpc)* |
| $\rho_T$, $\rho_F$, $\rho_R$ | `priority` | Priority weights of the criteria in the joint QP *(pyglobpc)* |
| $z$ | `z` | Decision variables of the joint QP, $z = [\bar{u}_T;\ \bar{u}_F;\ \bar{u}_R]$ *(pyglobpc)* |

## Equivalents in the 2000 paper

Desbiens, Hodouin and Plamondon (2000) use a different notation. The
main differences:

| 2000 paper | Course / code |
| --- | --- |
| $\tilde{G}$ (model inside the controller) | $G_T$ |
| $G_v$ (measured disturbance model) | $G_F$ |
| $G_\xi$ (unmeasured disturbance model) | $G_R$ |
| $G_T$, $G_F$, $G_R$ (reference models) | $G_{RT}$, $G_{RF}$, $G_{RR}$ |
| $Q$ (weighting filter on $u$) | $\Delta$ |

In the paper $G_T$ and $G_R$ are reference models; in the course and the
code they are the process and disturbance models.
