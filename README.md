# pyglobpc

A Python implementation of Global Predictive Control (GlobPC), the
model-based predictive control framework developed by André Desbiens
and co-workers at Université Laval.

![GlobPC functional diagram](images/globpc_diagram.svg)

*Functional diagram of GlobPC, adapted from Desbiens, Hodouin and Milot,
Model-Based Predictive Control: A General Framework (2016, updated
2020). For the symbols, see [NOTATION.md](NOTATION.md).*

**Status:** the controller is complete and tested for stable, linear
MIMO processes (support for integrating processes is planned). It
includes the three controllers with their reference models, lookahead on
known future setpoints and measured disturbances, operating points and
scaling, a choice of disturbance predictors (bias update, a stochastic
disturbance model G_R, or a Kalman filter), and limits on u and Δu,
solved as one QP with priority weights. Planned additions include limits
on outputs and states, limits that change at run time, manual mode with
bumpless transfer, and tuning aids; see [PLAN.md](PLAN.md).

## What GlobPC is

GlobPC is a predictive controller for stable linear processes, built on
an internal model control structure. Instead of one control criterion,
it uses three, each minimized by its own controller:

- **Tracking** (C_T): makes the predicted effect of u_T on the output
  follow a reference trajectory towards the setpoint.
- **Feedforward** (C_F): u_F is designed to cancel the predicted effect
  of the measured disturbances.
- **Regulation** (C_R): u_R is designed to cancel the estimated effect
  of the unmeasured disturbances, predicted over the horizon based on a
  disturbance model (a simple bias update, a stochastic disturbance
  model G_R, or a Kalman filter).

The control action is the sum of the three. Each controller has its own
reference model, horizons and weights, so the setpoint response and the
responses to measured and unmeasured disturbances can be tuned
separately.

## Aims of this package

- Multivariable GlobPC for both offline simulation and real-time use.
- Models given as discrete-time state-space models (python-control
  `StateSpace` objects or arrays).
- Unmeasured disturbance models given directly or designed as a Kalman
  filter, with state estimates available for monitoring.
- Constraints on the manipulated variables, with the three controllers
  solved together in one quadratic program.
- Notation that follows the course notes; see [NOTATION.md](NOTATION.md)
  for the symbols and [EQUATIONS.md](EQUATIONS.md) for the equations.

## Installation and tests

The distribution is named `pyglobpc`; the package is imported as
`globpc`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Development

This package was developed by Bill Tubbs with Claude Code, Anthropic's
AI coding assistant, using the Claude Opus 5.5 model (November–December
2026). Most of the code and documentation was written by Claude under
Bill's direction and review. Bill set the design, the notation and the
features. The implementation was checked against reference
implementations (the course's MATLAB functions, run in Octave, and
published examples such as the DMC furnace case of Cutler and Ramaker)
and is covered by unit tests of cases with known results. Commits made
with Claude's help are marked with a `Co-Authored-By` line.

## Licence

MIT; see [LICENSE](LICENSE).

## References

- A. Desbiens, D. Hodouin and É. Plamondon, "Global predictive control:
  a unified control structure for decoupling setpoint tracking,
  feedforward compensation and disturbance rejection dynamics", *IEE
  Proceedings – Control Theory and Applications*, 147(4), July 2000.
  DOI: [10.1049/ip-cta:20000443](https://doi.org/10.1049/ip-cta:20000443).
- A. Desbiens, D. Hodouin and M. Milot, *Model-Based Predictive Control:
  A General Framework*, course notes for GEL-7029 Observation et
  commande prédictive, Université Laval, August 2016 (updated 13 February
  2020).

This package is an independent implementation written from these
publications. It contains none of the original MATLAB code.
