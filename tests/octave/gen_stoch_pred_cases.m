% Generate test cases for globpc.prediction.stoch_pred_mats from the
% course function calcgh.m (Plamondon, Kettani and Desbiens), using GNU
% Octave. calcgh.m is expected in ../../matlab (not committed).
%
% Run from this folder:
%   octave --no-gui --quiet gen_stoch_pred_cases.m
%
% Writes ../data/stoch_pred_octave.json.

addpath('../../matlab')
rand('seed', 1); randn('seed', 1);

cases = {};

% SISO examples of -G_RR G_R. G_R = (1 - c q^-1)/(1 - q^-1) with
% G_RR = 1, as in the course example globpc11m.m (c = 0.7), and the
% DMC case c = 0, realized as x(k+1) = x(k) + xi(k),
% y(k) = (1 - c) x(k) + xi(k), with the sign of -G_RR applied to C, D.
for c = [0 0.7]
  for Hp = [1 5]
    cases{end+1} = struct('name', sprintf('siso_c%g_Hp%d', c, Hp), ...
      'A', 1, 'B', 1, 'C', -(1 - c), 'D', -1, 'Hp', Hp);
  end
end

% Random models with invertible D
for dims = [2 1; 3 2; 4 3]'
  n = dims(1); ny = dims(2);
  A = randn(n);
  A = 0.95 * A / max(abs(eig(A)));
  B = randn(n, ny); C = randn(ny, n); D = randn(ny) + 2 * eye(ny);
  for Hp = [1 4]
    cases{end+1} = struct('name', sprintf('rand_n%d_ny%d_Hp%d', n, ny, Hp), ...
      'A', A, 'B', B, 'C', C, 'D', D, 'Hp', Hp);
  end
end

for i = 1:numel(cases)
  c = cases{i};
  [K, L] = calcgh(c.A, c.B, c.C, c.D, c.Hp);
  % State update of stopred.m
  A_s = c.A - c.B * inv(c.D) * c.C;
  B_s = c.B * inv(c.D);
  % jsonencode writes single-row or single-column matrices as vectors,
  % so the Python tests reshape them using the model dimensions
  c.K = K; c.L = L; c.A_s = A_s; c.B_s = B_s;
  cases{i} = c;
end

fid = fopen('../data/stoch_pred_octave.json', 'w');
fprintf(fid, '%s\n', jsonencode(cases));
fclose(fid);
printf('Wrote %d cases\n', numel(cases));
