# Introduction

This document provides a basic introduction to the concept of Global Predictive Control
(GlobPC), and my take on the motivations behind its design by the researchers at Laval
University, as well as its specific benefits compared to other types of [model predictive
control (MPC)](https://en.wikipedia.org/wiki/Model_predictive_control).

To understand the specific aims of GlobPC it's good to start with a very general concept
of a control system, as shown in the following diagram (adapted from Desbiens et al. 2016).

![GlobPC functional diagram](images/control_system_diag.svg)

As well as the usual feedback loop from the process output measurements to the controller
and a setpoint signal, there is an additional measurement of one or more disturbances
affecting the process.  Note that the output measurement is not subtracted from the setpoint
prior to the controller, as in some basic control systems.  Here, both the setpoint and the
measurement are passed to the controller.

This general arrangement is compatible with a broad range of well-known control strategies
and techniques including setpoint filtering, feedforward control, internal model control,
2 and 3 degrees-of-freedom regulators, state estimation, full state feedback control,
disturbance estimation, predictive control, constraint handling, etc.

Another key insight from this control system arrangement is that the controller, regardless
of its design and specific features, has up to three input signals:

- a set point (to be tracked by the process output)
- a feedback signal from process output measurements (for correcting prediction errors and
  compensating for unmeasured disturbances)
- a signal from measurements of one or more disturbances (for feedforward compensation)

These signals are related to the three main functions that the controller must carry out. As
described by Desbiens and coworkers, these are:

| Function                      | Controller aim                                                    |
| ----------------------------- | ----------------------------------------------------------------- |
| Pure set point tracking       | To react to set point changes                                     |
| Pure feedforward compensation | To react to measured disturbance changes                          |
| Pure regulation               | To react to unmeasured disturbance changes and to modeling errors |

One of the main design features of GlobPC is that fulfilment of these three control objectives
is handled separately within the controller itself.  This allows the tuning and performance of
each sub-controller to be independently configured, similar to the concept of a three degrees-of-freedom controller (see, e.g., Wang and Rivera 2008).

## References

- A. Desbiens, D. Hodouin and M. Milot, *Model-Based Predictive Control:
  A General Framework*, course notes for GEL-7029 Observation et
  commande prédictive, Université Laval, August 2016 (updated 13 February
  2020).
- W. Wang and D. E. Rivera, Model predictive control for tactical decision-making in
  semiconductor manufacturing supply chain management, *IEEE Transactions on Control
  Systems Technology*, 16(5), 841–855, 2008. <https://doi.org/10.1109/TCST.2007.916327>
