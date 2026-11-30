# Test data

## pred_mats_octave.json

Reference prediction matrices E and F for `tests/test_prediction.py`,
generated on 29–30 November 2026 with GNU Octave 11.3.0 (control package
4.3.0) by the script
[tests/octave/gen_pred_mats_cases.m](../octave/gen_pred_mats_cases.m).
It runs two MATLAB functions, which are not in this repository and are
expected in `matlab/`:

- `pred_mats.m` by Bill Tubbs, with the fix to the 1-state branch
  (<https://github.com/billtubbs/mpc-code>, commit 59d391c).
- `calcef.m` by É. Plamondon, A. Kettani and A. Desbiens (Université
  Laval), from the GEL-7029 course code. Not redistributed here.

The file holds 28 cases, as a JSON list. Each case has:

- `name`: model type and horizons, e.g. `rand_n5_ny2_nu3_Hp6_Hc3`.
- `A`, `B`, `C`, `D`, `Hp`, `Hc`: the model and the horizons. 1-state
  SISO models, a 3-state 2-input model from `test_pred_funcs.m`, and
  random stable models (spectral radius 0.9) with direct feedthrough.
- `E`, `F`: the output of `pred_mats(A, B, C, D, Hp, Hc)`.
- `F_calcef`: the output of `calcef(A, B, C, D, Hp)`, for the 12 cases
  where its inputs match the control horizon (Hc = Hp if D = 0,
  Hc = Hp + 1 otherwise); empty for the others.

Octave's `jsonencode` writes single-row or single-column matrices as
vectors, so the tests reshape each array using the model dimensions.

## stoch_pred_octave.json

Reference stochastic prediction matrices K and L, and the predictor's
state update matrices A_s and B_s, for `tests/test_predictors.py`,
generated on 30 November 2026 with GNU Octave 11.3.0 by the script
[tests/octave/gen_stoch_pred_cases.m](../octave/gen_stoch_pred_cases.m).
It runs `calcgh.m` by É. Plamondon, A. Kettani and A. Desbiens, from the
GEL-7029 course code (not redistributed here, expected in `matlab/`).
A_s = A − B D⁻¹ C and B_s = B D⁻¹ are computed as in the course's
`stopred.m`.

The file holds 10 cases: SISO models of −G_RR·G_R with
G_R = (1 − c·q⁻¹)/(1 − q⁻¹) and G_RR = 1, for c = 0 (DMC) and c = 0.7
(the course example), and random models with invertible D. Each case
has `name`, `A`, `B`, `C`, `D`, `Hp`, `K`, `L`, `A_s` and `B_s`.
