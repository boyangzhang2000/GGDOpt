%% System Parameters Initialization
% This script implements robust beamforming optimization for multi-user MIMO systems
% with chance constraints and various approximation methods.

Nt = 64;                    % Number of transmit antennas
K = 8;                      % Number of users
sigmae2 = 0.002;            % Channel estimation error variance
sigmae = sqrt(sigmae2);     % Standard deviation of channel error
sigmai = 1;                 % Noise standard deviation
rho = 0.05;                 % Outage probability threshold
gamma = 0.5;                % Minimum SINR requirement
d = sqrt(chi2inv(1 - rho, 2 * Nt) / 2);  % Uncertainty set radius

% Initialize error covariance matrices
C = zeros(Nt, Nt, K);
for k = 1:K
    C(:, :, k) = sigmae2 * eye(Nt);
end

% Set random seed for reproducibility
rng(1);
% Generate random channel vectors
hbar = randn(Nt, K);

% Configure optimization solver options
options = optimoptions('fsolve', 'Display', 'none', ...
                      'Algorithm', 'levenberg-marquardt');

%% CVX Optimization - Perfect CSI Case
% This section solves the beamforming problem under perfect channel state information

cvx_begin sdp quiet
    variable S(Nt, Nt, K) semidefinite;  % K Hermitian PSD matrices

    % Objective: Minimize total transmit power (sum of traces)
    obj = 0;
    for i = 1:K
        obj = obj + trace(S(:, :, i));
    end
    minimize(obj);

    % Constraints: SINR_i ≥ gamma for each user
    for i = 1:K
        % Useful signal power: h_i^H S_i h_i
        signal_power = real(hbar(:, i)' * S(:, :, i) * hbar(:, i));
        
        % Interference power: sum_{k≠i} h_i^H S_k h_i
        interference = 0;
        for k = 1:K
            if k ~= i
                interference = interference + ...
                    real(hbar(:, i)' * S(:, :, k) * hbar(:, i));
            end
        end
        
        % SINR constraint (linear scale)
        signal_power >= gamma * (interference + sigmai^2);
    end
cvx_end

% Display optimization results
if strcmp(cvx_status, 'Solved')
    disp('Optimization successful!');
    disp(['Objective value (total trace): ', num2str(cvx_optval)]);
else
    disp(['Optimization failed. Status: ', cvx_status]);
end

% Convert matrix format and evaluate constraints
SS = cell(K, 1);
for k = 1:K
    SS{k} = S(:, :, k);
end
constrain(SS, Nt, K, hbar, sigmae, gamma, sigmai);

%% CVX Optimization - Bernstein-Type Approximation
% This section implements the Bernstein-type approximation for robust beamforming

cvx_begin sdp quiet
    % Variables
    variable S(Nt, Nt, K) semidefinite;  % Beamforming matrices
    variable t(K) nonnegative;           % Auxiliary variables
    
    % Objective: Minimize total transmit power
    obj = 0;
    for i = 1:K
        obj = obj + trace(S(:, :, i));
    end
    minimize(obj);
    
    % Constraints for each user
    for i = 1:K
        % Compute Q_i, r_i, s_i for Bernstein approximation
        Q_i = C(:, :, i)^(1/2) * ((1/gamma) * S(:, :, i) - ...
              sum(S(:, :, [1:i-1, i+1:K]), 3)) * C(:, :, i)^(1/2);
        r_i = C(:, :, i)^(1/2) * ((1/gamma) * S(:, :, i) - ...
              sum(S(:, :, [1:i-1, i+1:K]), 3)) * hbar(:, i);
        s_i = hbar(:, i)' * ((1/gamma) * S(:, :, i) - ...
              sum(S(:, :, [1:i-1, i+1:K]), 3)) * hbar(:, i) - sigmai^2;
        
        % Linear Matrix Inequality (LMI) constraint
        [Q_i + t(i) * eye(Nt), r_i; r_i', s_i - t(i) * d^2] >= 0;
    end
cvx_end

% Convert matrix format and evaluate constraints
SS = cell(K, 1);
for k = 1:K
    SS{k} = S(:, :, k);
end
constrain(SS, Nt, K, hbar, sigmae, gamma, sigmai);

%% CVX Optimization - Conservative Approximation
% This section implements a conservative approximation method

cvx_begin sdp
    % Variables
    variable S(Nt, Nt, K) semidefinite;  % Beamforming matrices
    variable x(K);                       % Auxiliary variables
    variable y(K) nonnegative;           % Auxiliary variables

    % Objective: Minimize total transmit power
    obj = 0;
    for i = 1:K
        obj = obj + trace(S(:, :, i));
    end
    minimize(obj);
    
    % Constraints for each user
    for i = 1:K
        % Compute Q_i, r_i, s_i
        Q_i = C(:, :, i)^(1/2) * ((1/gamma) * S(:, :, i) - ...
              sum(S(:, :, [1:i-1, i+1:K]), 3)) * C(:, :, i)^(1/2);
        r_i = C(:, :, i)^(1/2) * ((1/gamma) * S(:, :, i) - ...
              sum(S(:, :, [1:i-1, i+1:K]), 3)) * hbar(:, i);
        s_i = hbar(:, i)' * ((1/gamma) * S(:, :, i) - ...
              sum(S(:, :, [1:i-1, i+1:K]), 3)) * hbar(:, i) - sigmai^2;

        % First constraint: chance constraint approximation
        trace(Q_i) - sqrt(2 * log(1/rho)) * x(i) + log(rho) * y(i) + s_i >= 0;
        
        % Second constraint: norm constraint
        norm([vec(Q_i); sqrt(2) * r_i]) <= x(i);
        
        % Third constraint: matrix inequality
        y(i) * eye(Nt) + Q_i >= 0;
    end
cvx_end

% Convert matrix format and evaluate constraints
SS = cell(K, 1);
for k = 1:K
    SS{k} = S(:, :, k);
end
constrain(SS, Nt, K, hbar, sigmae, gamma, sigmai);

%% CVX Optimization - Fixed Margin Approach
% This section implements beamforming with fixed safety margin

z = 0.0;
cvx_begin sdp quiet
    variable S(Nt, Nt, K) semidefinite;  % K Hermitian PSD matrices

    % Objective: Minimize total transmit power
    obj = 0;
    for i = 1:K
        obj = obj + trace(S(:, :, i));
    end
    minimize(obj);

    % Constraints: SINR_i ≥ gamma with safety margin
    for i = 1:K
        % Useful signal power: h_i^H S_i h_i
        signal_power = real(hbar(:, i)' * S(:, :, i) * hbar(:, i));
        
        % Interference power: sum_{k≠i} h_i^H S_k h_i
        interference = 0;
        for k = 1:K
            if k ~= i
                interference = interference + ...
                    real(hbar(:, i)' * S(:, :, k) * hbar(:, i));
            end
        end
        
        % SINR constraint with safety margin
        signal_power - gamma * (interference + sigmai^2) >= z;
    end
cvx_end

% Convert matrix format and evaluate constraints
SS = cell(K, 1);
for k = 1:K
    SS{k} = S(:, :, k);
end
constrain(SS, Nt, K, hbar, sigmae, gamma, sigmai);

% Precompute parameters for Gaussian approximation
a = zeros(K, 1);
A = zeros(K, Nt, Nt);
b = zeros(K, Nt);
for i = 1:K
    Q_i = C(:, :, i)^(1/2) * ((1/gamma) * S(:, :, i) - ...
          sum(S(:, :, [1:i-1, i+1:K]), 3)) * C(:, :, i)^(1/2);
    r_i = C(:, :, i)^(1/2) * ((1/gamma) * S(:, :, i) - ...
          sum(S(:, :, [1:i-1, i+1:K]), 3)) * hbar(:, i);
    a(i) = 2 * norm(r_i);
    A(i, :, :) = 2 * Q_i;
    b(i, :) = 2 * r_i;
end

%% Data Generation for Training
% This section generates training data for machine learning approaches

N = 1000;                   % Number of training samples
z = zeros(K, 1);            % Safety margins
T = cell(N, 1);             % Store beamforming vectors
P = cell(N, 1);             % Store constraint satisfaction probabilities
min1 = 1000;                % Track minimum feasible power

n = 1;
while n <= N
    % Set safety margins based on progression
    for i = 1:K
        z(i) = -n/N * a(i) * norminv(rho);
    end
    
    % Solve optimization with current safety margins
    cvx_begin sdp quiet
        variable S(Nt, Nt, K) semidefinite;  % K Hermitian PSD matrices
    
        % Objective: Minimize total transmit power
        obj = 0;
        for i = 1:K
            obj = obj + trace(S(:, :, i));
        end
        minimize(obj);
    
        % Constraints with safety margins
        for i = 1:K
            % Useful signal power
            signal_power = real(hbar(:, i)' * S(:, :, i) * hbar(:, i));
            
            % Interference power
            interference = 0;
            for k = 1:K
                if k ~= i
                    interference = interference + ...
                        real(hbar(:, i)' * S(:, :, k) * hbar(:, i));
                end
            end
            
            % SINR constraint with safety margin
            signal_power - gamma * (interference + sigmai^2) >= z(i);
        end
    cvx_end
    
    % Convert to cell format
    SS = cell(K, 1);
    for k = 1:K
        SS{k} = S(:, :, k);
    end

    % Extract rank-one approximations if possible
    try
        s = zeros(Nt, K);
        for k = 1:K
            s(:, k) = rank_one(SS{k});
        end
    catch ME
        % Handle cases where rank-one decomposition fails
    end
    
    % Store results
    T{n} = reshape(s', [K, 1, Nt]);
    p = constrain(SS, Nt, K, hbar, sigmae, gamma, sigmai);
    P{n} = min(p);
    
    % Update minimum feasible power
    if all(p >= 1 - rho, 'all')
        min1 = min(min1, trace(sum(S, 3)));
    end
    
    n = n + 1;
end

% Save generated dataset
save("matrix.mat", "T", "P");

%% Eigenvalue Distribution Visualization
% Plot eigenvalue distribution of parameter matrix

categories = 1:Nt;  % Eigenvalue indices
probabilities = svd(a) / sum(svd(a));  % Normalized eigenvalues

% Create bar plot
figure;
bar(categories, probabilities);

% Add labels and formatting
title('Normalized Eigenvalue Distribution');
xlabel('Eigenvalue Index');
ylabel('Normalized Magnitude');

% Adjust x-axis ticks
xticks(1:Nt);
xtickangle(90);  % Rotate labels for better readability
grid on;

%% Sample Evaluation - Batch Processing
% Evaluate multiple samples from saved files

min1 = 1000;
for i = 1:20
    load(['./img', num2str(i-1), '.mat']);
    [trS, con] = test_sample(sample_out, Nt, K, hbar, sigmae, gamma, sigmai);
    if all(con >= 1 - rho - 0.01, 'all')
        min1 = min(min1, trS);
        if trS < 0.1253
            disp(['Found better solution at file: img', num2str(i-1), '.mat']);
        end
    end
end

%% Single Sample Evaluation
% Evaluate a specific sample

[trS, con] = test_sample(sample_out(1, :, :), Nt, K, hbar, sigmae, gamma, sigmai);
disp(['Trace: ', num2str(trS)]);
disp(['Constraints: ', num2str(con')]);

%% Multiple Samples Evaluation
% Evaluate all samples in a dataset

min1 = 1000;
for i = 1:size(sample_out, 1)
    [trS, con] = test_sample(squeeze(sample_out(i, :, :)), Nt, K, ...
                            hbar, sigmae, gamma, sigmai);
    if all(con >= 1 - rho - 0.01, 'all')
        min1 = min(min1, trS);
        if trS < 0.1489
            disp(['Better solution at sample: ', num2str(i)]);
        end
    end
end

%% Gaussian Approximation Helper Function
% Compute minimum safety margin using Gaussian approximation

function z_min = compute_z_min_Gaussian(A, b, rho)
    % Gaussian approximation for chance constraints
    % Assumes quadratic form follows Gaussian distribution
    
    mu = 0.5 * trace(A);          % Expected value: E[0.5*e'*A*e] = 0.5*tr(A)
    sigma2 = 0.5 * norm(A, 'fro')^2 + norm(b)^2; % Variance of quadratic form
    
    z_min = -norminv(rho) * sqrt(sigma2) - mu;
end

%% Sample Analysis
% Analyze samples from diffusion model output

load('img0.mat');
num_samples = 100;
SS = cell(K, 1);
fval_list = zeros(num_samples, 1);
con_list = zeros(K, num_samples);

min1 = 1000;
for i = 1:num_samples
    tr_val = 0;
    for k = 1:K
        ss = squeeze(sample_out(i, k, :));
        SS{k} = ss * ss';
        tr_val = tr_val + trace(SS{k});
    end
    fval_list(i) = tr_val;
    con_list(:, i) = constrain(SS, Nt, K, hbar, sigmae, gamma, sigmai);
    if all(con_list(:, i) >= 1 - 0.1, 'all')
        min1 = min(min1, tr_val);
    end
end

%% Visualization of Beamforming Matrices
% Generate and save visualizations of beamforming matrices

t = 0;
load(sprintf('img%s.mat', num2str(t)));

for i = 1:10
    ss = squeeze(sample_out(i, 2, :));
    SS = ss * ss';
    normalized_matrix = mat2gray(SS); 

    figure;
    imshow(normalized_matrix);
    imwrite(normalized_matrix, ...
            sprintf('img%s_%s.png', num2str(t), num2str(i)));
end