# GlobPC equations

This document sets out the equations that pyglobpc implements, in the
package's own notation. It is written for readers who know model
predictive control (MPC) but not GlobPC. For the concepts behind GlobPC,
see [INTRODUCTION.md](INTRODUCTION.md); for a list of the symbols and
their names in the code, see [NOTATION.md](NOTATION.md).

The equations follow sections 3 and 4 of the course notes (Desbiens et
al., 2016, updated 2020), with some differences, which are noted where
they occur. The main ones are:

- the predictions of the unmeasured disturbance effect come from a
  state estimator, which may be a Kalman filter;
- each controller can have its own horizons and weights;
- with constraints, the three controllers are solved together in one
  quadratic program (QP) that keeps their separate tuning.

## 1. Models

All models are linear, discrete-time and in state-space form. The
subscript on each model's matrices names its input signal.

Process model $G_T$, from the control action $u$ to the output $y$:

$$
x_T(k+1) = A\,x_T(k) + B\,u(k), \qquad y_T(k) = C\,x_T(k)
$$

$G_T$ must be strictly proper ($D = 0$), because $y_T(k)$ is needed
before $u(k)$ is calculated. It should also be stable (see
[section 5](#5-why-the-copies-of-g_t-work-superposition)).

Measured disturbance model $G_F$, from the measured disturbance $d$ to
$y$:

$$
x_F(k+1) = A_d\,x_F(k) + B_d\,d(k), \qquad
y_F(k) = C_d\,x_F(k) + D_d\,d(k)
$$

Unmeasured disturbance model $G_R$, from white noise $\xi$ to $y_R$, the
effect of the unmeasured disturbances on $y$:

$$
x(k+1) = A_\xi\,x(k) + B_\xi\,\xi(k), \qquad
y_R(k) = C_\xi\,x(k) + D_\xi\,\xi(k)
$$

$\xi$ is a modelling construct, not a physical signal. Alternatively,
the regulation controller can be given a state estimator in place of
$G_R$ ([section 3](#3-disturbance-predictor)).

Reference models $G_{RT}$, $G_{RF}$ and $G_{RR}$ set the desired
responses to setpoint changes, measured disturbances and unmeasured
disturbances. For example, for $G_{RT}$, with setpoint $w_T$:

$$
x_{RT}(k+1) = A_{RT}\,x_{RT}(k) + B_{RT}\,w_T(k), \qquad
r_T(k) = C_{RT}\,x_{RT}(k) + D_{RT}\,w_T(k)
$$

A reference model equal to the identity asks for an immediate response.

All signals are scaled deviations from operating points, e.g.
$y_s = (y - y_{op}) / y_{scale}$, and likewise for $u$, $d$ and the
setpoints. The subscript $s$ is dropped below. The weights apply to the
scaled variables.

## 2. Internal model and residual

The process model runs in parallel with the process, driven by the
control action applied, and the measured disturbance model by the
measured disturbance. At time $k$, after measuring $y(k)$ and $d(k)$:

$$
y_T(k) = C\,x_T(k), \qquad y_F(k) = C_d\,x_F(k) + D_d\,d(k)
$$

$$
y_R(k) = y(k) - y_T(k) - y_F(k)
$$

$y_R(k)$ is the part of the measured output that the models don't
explain: the current effect of the unmeasured disturbances, plus
measurement noise and model error. It is the same quantity as DMC's
bias. This is the internal model control (IMC) structure: the models
are never corrected by the measurements; the measurements only enter
through $y_R$.

Without a feedforward controller $C_F$, $y_F = 0$, and the effect of
$d$ stays in $y_R$.

## 3. Disturbance predictor

The regulation controller needs predictions of $y_R$ over its horizon.
In pyglobpc they always come from a steady-state linear state estimator
with state matrix $A_e$, output matrix $C_e$ and filter gain $K$ (the
gain of the filtering form). With $\hat{x}_e(k \vert k-1)$, the
prediction of the estimator's state from the measurements up to $k-1$:

$$
\hat{x}_e(k \vert k) = \hat{x}_e(k \vert k-1)
  + K\,\big(y_R(k) - C_e\,\hat{x}_e(k \vert k-1)\big)
$$

$$
\hat{y}_R(k+i \vert k) = C_e A_e^{\,i}\,\hat{x}_e(k \vert k),
\qquad i = 0, 1, \dots, H_{P,R}
$$

$$
\hat{x}_e(k+1 \vert k) = A_e\,\hat{x}_e(k \vert k)
$$

Stacking the predictions for $i = 1, \dots, H_{P,R}$ gives
$\hat{\mathbf{Y}}_R = \Phi\,\hat{x}_e(k \vert k)$, with
$\Phi = [C_e A_e;\ C_e A_e^2;\ \dots;\ C_e A_e^{H_{P,R}}]$.
$\hat{y}_R(k \vert k)$ is the filtered estimate of the current value.

There are three ways to obtain the estimator (see the diagrams in
[NOTATION.md](NOTATION.md#predictions)).

**Inverted stochastic disturbance model** (the course's stochastic
predictor, section 4.3.5). $G_R$ must be biproper ($D_\xi$ square and
invertible). The noise is reconstructed as
$\hat{\xi}(k) = D_\xi^{-1}\big(y_R(k) - C_\xi\,x(k)\big)$ and its future
values are predicted as zero, so $\hat{y}_R$ is the free response of
$G_R$. As an estimator, its state is $x_e = [x;\ \xi]$, with

$$
A_e = \begin{bmatrix} A_\xi & B_\xi \\ 0 & 0 \end{bmatrix}, \qquad
C_e = \begin{bmatrix} C_\xi & D_\xi \end{bmatrix}, \qquad
K = \begin{bmatrix} 0 \\ D_\xi^{-1} \end{bmatrix}
$$

This estimator trusts $y_R(k)$ completely:
$\hat{y}_R(k \vert k) = y_R(k)$.

**Bias update** (the default, as in DMC). The special case
$G_R = 1/(1 - q^{-1})$, an integrator, for each output. Then
$\hat{y}_R(k+i \vert k) = y_R(k)$ for all $i$: the current value is held
over the horizon.

**Kalman filter.** A model of the disturbances driven by white process
noise $v$, with measurement noise $e$:

$$
x_e(k+1) = A_e\,x_e(k) + B_e\,v(k), \qquad y_R(k) = C_e\,x_e(k) + e(k)
$$

with covariances $Q$ and $R$. The gain is
$K = P C_e^\top (C_e P C_e^\top + R)^{-1}$, where $P$ is the
steady-state covariance of the prediction error, the solution of the
discrete algebraic Riccati equation. `disturbance_model` builds such a
model from $G_T$, with random-walk disturbances at chosen inputs or
outputs of $G_T$:

$$
x_e = \begin{bmatrix} x_G \\ p_{in} \\ p_{out} \end{bmatrix}, \qquad
\begin{aligned}
x_G(k+1) &= A\,x_G(k) + B_{in}\,p_{in}(k) \\
p(k+1) &= p(k) + v(k) \\
y_R(k) &= C\,x_G(k) + D_{in}\,p_{in}(k) + E_{out}\,p_{out}(k) + e(k)
\end{aligned}
$$

where $B_{in}$ and $D_{in}$ are the columns of $B$ and $D$ for the
chosen inputs, and $E_{out}$ selects the chosen outputs. $x_G$ is the
estimator's own copy of $G_T$'s states. It has no input $u$, because
$y_R$ already excludes the effect of $u$: $x_G$ is driven only by the
input disturbances, so it represents their effect on the process
states, the difference between the process states and the open-loop
model $x_T$. So $x_T(k) + \hat{x}_G(k \vert k)$ is an estimate of the
process states, corrected by the measurements.

## 4. The three controllers

Each controller $C_i$, $i \in \{T, F, R\}$, has its own copy of $G_T$,
driven only by its own share $u_i$ of the control action:

$$
x_{Ti}(k+1) = A\,x_{Ti}(k) + B\,u_i(k), \qquad
y_{T\text{-}i}(k) = C\,x_{Ti}(k)
$$

so $y_{T\text{-}i}$ is the effect of $u_i$ on the output. Each controller
makes its $y_{T\text{-}i}$ follow its own reference trajectory $r_i$.

### Output predictions

With the moves held constant after the control horizon,
$u_i(k+j) = u_i(k+H_{C,i}-1)$ for $j \ge H_{C,i}$, the predictions over
the prediction horizon are (course section 4.3.2)

$$
\mathbf{Y}_i = E_i\,x_{Ti}(k) + F_i\,\bar{u}_i
$$

where $\mathbf{Y}_i$ stacks $y_{T\text{-}i}(k+1), \dots,
y_{T\text{-}i}(k+H_{P,i})$ and $\bar{u}_i$ stacks $u_i(k), \dots,
u_i(k+H_{C,i}-1)$. For example, for $H_P = 3$ and $H_C = 2$:

$$
E = \begin{bmatrix} CA \\ CA^2 \\ CA^3 \end{bmatrix}, \qquad
F = \begin{bmatrix}
  CB & 0 \\
  CAB & CB \\
  CA^2B & CAB + CB
\end{bmatrix}
$$

The last block column of $F$ sums the effects of the moves held after
the control horizon.

### Reference predictions

The reference trajectories are predicted from the reference models
(course sections 4.3.3 to 4.3.5), with the same construction as the
output predictions. $\mathbf{R}_i$ stacks $r_i(k+1), \dots,
r_i(k+H_{P,i})$.

**Tracking.** $r_T = G_{RT}\,w_T$:

$$
\mathbf{R}_T = M_T\,x_{RT}(k) + N_T\,\bar{w}_T
$$

where $\bar{w}_T$ stacks $w_T(k), \dots, w_T(k+H_{P,T})$: known future
setpoints (`w_future`), or the current setpoint held.

**Feedforward.** The setpoint is $w_F = -y_F$, the cancellation of the
measured disturbance's effect, so $r_F = -G_{RF}\,G_F\,d$. Its predictor
is the series connection of $G_F$, $-1$ and $G_{RF}$, with state
$x_{RF}$:

$$
\mathbf{R}_F = M_F\,x_{RF}(k) + N_F\,\bar{d}
$$

where $\bar{d}$ stacks $d(k), \dots, d(k+H_{P,F})$: known future values
(`d_future`), or the current value held.

**Regulation.** The setpoint is $w_R = -\hat{y}_R$, the cancellation of
the unmeasured disturbances' effect, so $r_R = -G_{RR}\,\hat{y}_R$. Its
current value and future values come from the disturbance predictor,
and are filtered by $G_{RR}$, with state $x_{GRR}$:

$$
\mathbf{R}_R = M_R\,x_{GRR}(k) + N_R\,\bar{w}_R, \qquad
\bar{w}_R = -\begin{bmatrix}
  \hat{y}_R(k \vert k) \\ \hat{\mathbf{Y}}_R
\end{bmatrix}
$$

The course instead predicts $r_R$ with the stochastic predictor of
$-G_{RR}\,G_R$, $\mathbf{R}_R = K_R\,x_{RR}(k) + L_R\,r_R(k)$. For a
$G_R$, the two give the same predictions. Separating the estimator from
$G_{RR}$ allows any estimator, such as a Kalman filter.

### Criterion and control law

Each controller minimizes (course sections 4.4 and 4.5)

$$
J_i = \big\lVert \mathbf{R}_i - \mathbf{Y}_i \big\rVert^2_{\Psi_i}
    + \big\lVert P_i\,\bar{u}_i - Q_i\,u_i(k-1) \big\rVert^2_{\Lambda_i}
$$

where $\lVert z \rVert^2_W = z^\top W z$. $P_i\,\bar{u}_i - Q_i\,u_i(k-1)$
stacks the increments $u_i(k) - u_i(k-1), \dots$, with

$$
P_i = \begin{bmatrix}
  I & 0 & \cdots & 0 \\
  -I & I & \cdots & 0 \\
  \vdots & \ddots & \ddots & \vdots \\
  0 & \cdots & -I & I
\end{bmatrix}, \qquad
Q_i = \begin{bmatrix} I \\ 0 \\ \vdots \\ 0 \end{bmatrix}
$$

Note that $u_i(k-1)$ is the controller's own previous action, not the
total $u(k-1)$. $\Psi_i$ and $\Lambda_i$ are block-diagonal weights on
the output errors and the control increments.

With $H_i = \mathbf{R}_i - E_i\,x_{Ti}(k)$, the part of the error that
doesn't depend on $\bar{u}_i$, the minimum is at

$$
\bar{u}_i^{*} = G_i^{-1}\big(F_i^\top \Psi_i\,H_i
  + P_i^\top \Lambda_i Q_i\,u_i(k-1)\big)
  = K_{H,i}\,H_i + K_{u,i}\,u_i(k-1)
$$

with Hessian $G_i = F_i^\top \Psi_i F_i + P_i^\top \Lambda_i P_i$. The
gains $K_{H,i}$ and $K_{u,i}$ are constant and computed once. Only the
first move, $u_i(k)$, is applied.

## 5. Why the copies of G_T work (superposition)

The control action is the sum of the three controllers' actions:

$$
u(k) = u_T(k) + u_F(k) + u_R(k)
$$

$G_T$ is linear, so if the states start consistently (e.g. all zero),
the process model's state is the sum of the three copies' states,
$x_T = x_{TT} + x_{TF} + x_{TR}$, and
$y_T = y_{T\text{-}T} + y_{T\text{-}F} + y_{T\text{-}R}$. Combined with
the definition of $y_R$:

$$
y = y_{T\text{-}T} + y_{T\text{-}F} + y_{T\text{-}R} + y_F + y_R
$$

The output splits into five parts, three of which the controllers
manipulate. If each controller made its part follow its reference
exactly, with $y_{T\text{-}T} = G_{RT}\,w_T$,
$y_{T\text{-}F} = -G_{RF}\,y_F$ and $y_{T\text{-}R} = -G_{RR}\,y_R$:

$$
y = G_{RT}\,w_T + (1 - G_{RF})\,y_F + (1 - G_{RR})\,y_R
$$

So the reference models set the three responses independently: to the
setpoint, to the measured disturbance and to the unmeasured
disturbances. This is the sense in which GlobPC has three degrees of
freedom.

All the models inside the controller run open loop: none of their
states is corrected by the measurements. The measurements enter only
through $y_R$, which only the regulation controller $C_R$ uses.

- Each copy $x_{Ti}$ is used by its controller $C_i$ at every time step
  as the starting point of its predictions, to decide the next control
  action $u_i(k)$. That action then advances the copy to
  $x_{Ti}(k+1)$, the starting point at the next time step.
- The process model $x_T$ (section 2) is driven by the total $u$ and is
  equal to the sum of the copies, $x_T = x_{TT} + x_{TF} + x_{TR}$.

For a stable $G_T$, all these states and the disturbance effects $y_F$
and $y_R$ stay finite. For an unstable $G_T$, $y_R$ can grow without
limit under a persistent disturbance, even while $y$ stays finite.
$C_R$ then makes $y_{T\text{-}R}$ follow a reference that grows without
limit, so $u_R$, $x_{TR}$ and $x_T$ grow too. This is why GlobPC is
restricted to stable processes (integrating processes need a ramp
disturbance model; see [PLAN.md](PLAN.md#out-of-scope)).

If the control action applied differs from the one calculated (e.g.
after clipping or an operator override), the difference is assigned to
$u_R$ (or, without $C_R$, to $u_T$ or $u_F$), so that the copies still
add up to the applied $u$.

## 6. State updates

After $u(k)$ is applied, the states advance to time $k+1$:

$$
\begin{aligned}
x_T(k+1) &= A\,x_T(k) + B\,u(k) \\
x_F(k+1) &= A_d\,x_F(k) + B_d\,d(k) \\
x_{Ti}(k+1) &= A\,x_{Ti}(k) + B\,u_i(k), && i \in \{T, F, R\} \\
x_{RT}(k+1) &= A_{RT}\,x_{RT}(k) + B_{RT}\,w_T(k) \\
x_{RF}(k+1) &= A_{RF}\,x_{RF}(k) + B_{RF}\,d(k) \\
x_{GRR}(k+1) &= A_{RR}\,x_{GRR}(k) + B_{RR}\,w_R(k) \\
\hat{x}_e(k+1 \vert k) &= A_e\,\hat{x}_e(k \vert k)
\end{aligned}
$$

where $(A_{RF}, B_{RF})$ are the matrices of the series connection of
$G_F$, $-1$ and $G_{RF}$.

## 7. Constrained GlobPC

The limits apply to the total control action, so the three controllers
can't be solved separately. Each criterion can be written in terms of
its unconstrained minimum:

$$
J_i = (\bar{u}_i - \bar{u}_i^{*})^\top G_i\,(\bar{u}_i - \bar{u}_i^{*})
  + \text{const}
$$

The joint problem, over $z = [\bar{u}_T;\ \bar{u}_F;\ \bar{u}_R]$, is

$$
\min_z \ \sum_i \rho_i\,J_i
\quad \text{subject to} \quad
\begin{aligned}
u_{min} &\le u(k+j) \le u_{max} \\
\Delta u_{min} &\le u(k+j) - u(k+j-1) \le \Delta u_{max}
\end{aligned}
\qquad j = 0, \dots, H_u - 1
$$

where $u(k+j) = \sum_i u_i(k+j)$, each $u_i$ is held at its last value
after its control horizon, $H_u$ is the constraint horizon (by default
the longest control horizon) and $\rho_i > 0$ are priority weights. The
Hessian, $\mathrm{blockdiag}(\rho_i G_i)$, and the constraint matrix are
constant; only the linear term and the bounds on the increments, which
depend on $u(k-1)$, change from step to step.

- When no constraint is active, the solution is $\bar{u}_i^{*}$ for each
  controller, the unconstrained GlobPC, and the priority weights have no
  effect. pyglobpc checks this first and solves the QP only when needed.
- When a constraint is active, the controllers with the larger
  $\rho_i G_i$ give way less.
- Holding $u$ at $u(k-1)$ always satisfies the limits, so the QP is
  always feasible as long as $u(k-1)$ is within them.

The course's constrained GlobPC (section 4.6) uses a single cost
function with one set of horizons and weights for all three controllers;
only the reference models differ. The formulation above keeps each
controller's own tuning.

## 8. Special cases

**DMC.** With $G_R = 1/(1 - q^{-1})$ (bias update), immediate reference
models ($G_{RT} = G_{RF} = G_{RR} = 1$) and the same horizons and weights for
the three controllers, the three controllers add up to one controller
tracking $r_T - \hat{y}_F - \hat{y}_R$: Dynamic Matrix Control (Cutler
and Ramaker, 1980) in state-space form. This is checked against the DMC
furnace example in the dmc-1980 repository.

**Kalman filter and G_R.** A steady-state linear estimator is
equivalent, for the predictions of $y_R$, to the disturbance model in
innovations form

$$
G_R(q) = C_e\,(qI - A_e)^{-1} A_e K + I
$$

given to GlobPC as $G_R$. The tests check that both give the same
control actions.

## References

- A. Desbiens, D. Hodouin and M. Milot, *Model-Based Predictive Control:
  A General Framework*, course notes for GEL-7029 Observation et
  commande prédictive, Université Laval, August 2016 (updated 13 February
  2020).
- A. Desbiens, D. Hodouin and É. Plamondon, "Global predictive control:
  a unified control structure for decoupling setpoint tracking,
  feedforward compensation and disturbance rejection dynamics", *IEE
  Proceedings – Control Theory and Applications*, 147(4), 465–475, 2000.
- C. R. Cutler and B. L. Ramaker, "Dynamic Matrix Control — A Computer
  Control Algorithm", *Proceedings of the Joint Automatic Control
  Conference*, San Francisco, 1980.
