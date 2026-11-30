% Generate test cases for globpc.prediction.pred_mats from the MATLAB
% function pred_mats.m (Bill Tubbs, https://github.com/billtubbs/mpc-code)
% and from calcef.m (Plamondon, Kettani and Desbiens, course code), using
% GNU Octave. Both are expected in ../../matlab (not committed).
%
% Run from this folder:
%   octave --no-gui --quiet gen_pred_mats_cases.m
%
% Writes ../data/pred_mats_octave.json.
%
% calcef(A,B,C,D,Hp) returns F for the inputs u(k), ..., u(k+Hp-1), plus
% u(k+Hp) when D is not zero, with no control horizon. It is stored as
% F_calcef for the cases with Hc = Hp (D = 0) or Hc = Hp + 1 (D ~= 0).

pkg load control
addpath('../../matlab')
rand('seed', 0); randn('seed', 0);

cases = {};

% 1-state SISO models, without and with direct feedthrough
for hp_hc = [1 1; 3 3; 5 5; 5 3; 10 1]'
  cases{end+1} = struct('name', sprintf('siso1_Hp%d_Hc%d', hp_hc), ...
    'A', -0.9, 'B', 0.1, 'C', 1, 'D', 0, 'Hp', hp_hc(1), 'Hc', hp_hc(2));
end
for hp_hc = [1 1; 3 3; 3 2; 3 4; 5 3]'
  cases{end+1} = struct('name', sprintf('siso1_D_Hp%d_Hc%d', hp_hc), ...
    'A', -0.9, 'B', 0.1, 'C', 1, 'D', 0.5, 'Hp', hp_hc(1), 'Hc', hp_hc(2));
end

% 3-state, 2-input, 1-output model from test_pred_funcs.m
A = [0.7 1 0; 0 1 1; 0 0 1];
B = [1 0; 0 0; 0 1];
C = [0.3 0 0];
D = zeros(1, 2);
for hp_hc = [1 1; 3 3; 4 2]'
  cases{end+1} = struct('name', sprintf('mimo3_Hp%d_Hc%d', hp_hc), ...
    'A', A, 'B', B, 'C', C, 'D', D, 'Hp', hp_hc(1), 'Hc', hp_hc(2));
end

% Random stable models with direct feedthrough
for dims = [2 1 1; 5 2 3; 4 3 2]'
  n = dims(1); ny = dims(2); nu = dims(3);
  % drss is not implemented in Octave: scale a random A to a spectral
  % radius of 0.9
  A = randn(n);
  A = 0.9 * A / max(abs(eig(A)));
  B = randn(n, nu); C = randn(ny, n); D = randn(ny, nu);
  for hp_hc = [1 1; 3 2; 6 3; 4 5; 6 7]'
    cases{end+1} = struct( ...
      'name', sprintf('rand_n%d_ny%d_nu%d_Hp%d_Hc%d', n, ny, nu, hp_hc), ...
      'A', A, 'B', B, 'C', C, 'D', D, ...
      'Hp', hp_hc(1), 'Hc', hp_hc(2));
  end
end

for i = 1:numel(cases)
  c = cases{i};
  [E, F] = pred_mats(c.A, c.B, c.C, c.D, c.Hp, c.Hc);
  % jsonencode writes single-row or single-column matrices as vectors,
  % so the Python tests reshape them using the model dimensions
  c.E = E; c.F = F;
  % Comparison with calcef where its inputs match the control horizon
  c.F_calcef = [];
  if c.Hc == c.Hp + any(c.D(:))
    [E_ref, F_ref] = calcef(c.A, c.B, c.C, c.D, c.Hp);
    assert(max(abs(E(:) - E_ref(:))) < 1e-12)
    c.F_calcef = F_ref;
  end
  cases{i} = c;
end

fid = fopen('../data/pred_mats_octave.json', 'w');
fprintf(fid, '%s\n', jsonencode(cases));
fclose(fid);
printf('Wrote %d cases\n', numel(cases));
