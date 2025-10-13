%% Distribution Analysis for Diffusion Processes
% This script analyzes the behavior of diffusion processes with different guidance
% strategies and compares empirical distributions with theoretical predictions.

%% Initial Distribution Setup
rng(0);  % Set random seed for reproducibility
a = -sqrt(3);   % Lower bound for uniform distribution
b = sqrt(3);    % Upper bound for uniform distribution
n_samples = 10000; % Number of random samples

% Generate Gaussian distributed random numbers (mean=2, variance=1)
uniform_data = randn(n_samples, 1) + 2;

% Compute mean and variance
mean_val = mean(uniform_data);
var_val = var(uniform_data);

% Display results
fprintf('Mean: %.4f\n', mean_val);
fprintf('Variance: %.4f\n', var_val);

% Plot histogram with theoretical PDF
figure;
histogram(uniform_data, 50, 'Normalization', 'pdf', ...
          'FaceColor', [0.7, 0.7, 0.9]);
hold on;

% Theoretical Gaussian PDF (mean=2, variance=1)
x = linspace(-2, 6, 1000);
pdf_theoretical = normpdf(x, 2, 1);

% Plot theoretical distribution (red dashed line)
plot(x, pdf_theoretical, 'r--', 'LineWidth', 2);

% Add vertical dashed line at x=0 (black dashed line)
xline(0, 'k--', 'LineWidth', 1.5);

% Add labels and legend
legend('Empirical Histogram', 'Theoretical PDF', 'Location', 'northeast');
title('Initial Distribution (Gaussian, Mean=2, Variance=1)');
xlabel('Value');
ylabel('Probability Density');
grid on;
hold off;

% Save high-quality figure
fig = gcf;
filename = 'Initial_Distribution.png';
resolution_dpi = 1200;
fig.PaperUnits = 'inches';
fig.PaperPosition = [0, 0, 10, 6];
fig.PaperPositionMode = 'manual';
print(fig, filename, '-dpng', ['-r', num2str(resolution_dpi)], '-image');

% Prepare data for saving in cell format
T = cell(n_samples, 1);  % Initialize 10000x1 cell array
for i = 1:n_samples
    T{i} = reshape(uniform_data(i), [1, 1, 1]);  % Reshape to 1x1x1
end

% Save to 'matrix.mat'
% save('matrix.mat', 'T');

%% Forward Process Distribution Analysis
% Analyze the distribution after forward diffusion process
data = [];
for i = 1:1000
    load(['./forward/img', num2str(i - 1), '.mat'])
    data = [data, sample_out];
end

figure;
histogram(data, 50, 'Normalization', 'pdf', ...
          'FaceColor', [0.7, 0.7, 0.9]);
hold on;

% Theoretical distributions for comparison
x = linspace(-4, 4, 1000);
pdf_theoretical = normpdf(x, 0, 1);  % Target distribution
pdf_initial = normpdf(x, 2, 1);     % Initial distribution

% Plot theoretical distributions
plot(x, pdf_theoretical, 'r--', 'LineWidth', 2);
plot(x, pdf_initial, 'Color', [0.7, 0.7, 0.7], ...
     'LineStyle', '--', 'LineWidth', 2);

% Add vertical reference line
xline(0, 'k--', 'LineWidth', 1.5);

% Add labels and legend
legend('Empirical Histogram', 'Target PDF', 'Initial PDF', ...
       'Location', 'northeast');
title('Forward Process Distribution (Mean=0, Variance=1)');
xlabel('Value');
ylabel('Probability Density');
grid on;
hold off;

% Save figure
fig = gcf;
filename = 'Forward_Distribution.png';
resolution_dpi = 1200;
fig.PaperUnits = 'inches';
fig.PaperPosition = [0, 0, 10, 6];
fig.PaperPositionMode = 'manual';
print(fig, filename, '-dpng', ['-r', num2str(resolution_dpi)], '-image');

%% Sampling Without Guidance Analysis
% Analyze samples generated without guidance
data = [];
for i = 1:1000
    load(['./sample_without_guidance/img', num2str(i - 1), '.mat'])
    data = [data, sample_out];
end

figure;
histogram(data, 50, 'Normalization', 'pdf', ...
          'FaceColor', [0.7, 0.7, 0.9]);
hold on;

% Theoretical distributions
x = linspace(-2, 6, 1000);
pdf_theoretical = normpdf(x, 2, 1);  % Expected distribution
pdf_initial = normpdf(x, 0, 1);     % Initial noise distribution

% Plot theoretical distributions
plot(x, pdf_theoretical, 'r--', 'LineWidth', 2);
plot(x, pdf_initial, 'Color', [0.7, 0.7, 0.7], ...
     'LineStyle', '--', 'LineWidth', 2);

% Add vertical reference line
xline(0, 'k--', 'LineWidth', 1.5);

% Add labels and legend
legend('Empirical Histogram', 'Theoretical PDF', 'Initial PDF', ...
       'Location', 'northeast');
title('Sampling Without Guidance');
xlabel('Value');
ylabel('Probability Density');
grid on;
hold off;

% Save figure
fig = gcf;
filename = 'Sample_Without_Guidance.png';
resolution_dpi = 1200;
fig.PaperUnits = 'inches';
fig.PaperPosition = [0, 0, 10, 6];
fig.PaperPositionMode = 'manual';
print(fig, filename, '-dpng', ['-r', num2str(resolution_dpi)], '-image');

%% Sampling With Linear Guidance Analysis
% Analyze samples generated with linear guidance
data = [];
for i = 1:1000
    load(['./sample_with_guidance/img', num2str(i - 1), '.mat'])
    data = [data, sample_out];
end

figure;
histogram(data, 50, 'Normalization', 'pdf', ...
          'FaceColor', [0.7, 0.7, 0.9]);
hold on;

% Theoretical distributions
x = linspace(-2, 8, 1000);
scale = 3;
pdf_theoretical = normpdf(x, (2 + scale), 1);  % Shifted distribution
pdf_initial = normpdf(x, 0, 1);               % Initial noise
pdf_sample = normpdf(x, 2, 1);                % Unguided sampling

% Plot theoretical distributions
plot(x, pdf_theoretical, 'r--', 'LineWidth', 2);
plot(x, pdf_initial, 'Color', [0.7, 0.7, 0.7], ...
     'LineStyle', '--', 'LineWidth', 2);
plot(x, pdf_sample, 'Color', [0.7, 1, 1], ...
     'LineStyle', '--', 'LineWidth', 2);

% Add vertical reference line
xline(0, 'k--', 'LineWidth', 1.5);

% Add labels and legend
legend('Empirical Histogram', 'Theoretical PDF', 'Initial PDF', ...
       'Without Guidance', 'Location', 'northeast');
title('Sampling With Linear Guidance');
xlabel('Value');
ylabel('Probability Density');
grid on;
hold off;

% Save figure
fig = gcf;
filename = 'Sample_With_Guidance.png';
resolution_dpi = 1200;
fig.PaperUnits = 'inches';
fig.PaperPosition = [0, 0, 10, 6];
fig.PaperPositionMode = 'manual';
print(fig, filename, '-dpng', ['-r', num2str(resolution_dpi)], '-image');

%% Sampling With Quadratic Guidance Analysis
% Analyze samples generated with quadratic guidance
data = [];
for i = 1:1000
    load(['./sample_with_quadratic_guidance/img', num2str(i - 1), '.mat'])
    data = [data, sample_out];
end

figure;
histogram(data, 50, 'Normalization', 'pdf', ...
          'FaceColor', [0.7, 0.7, 0.9]);
hold on;

% Theoretical distributions
x = linspace(-2, 4, 1000);
scale = 1;
% Theoretical distribution for quadratic guidance
pdf_theoretical = normpdf(x, (2 - scale) / (1 + scale), 1 / sqrt(1 + scale));
pdf_initial = normpdf(x, 0, 1);     % Initial noise
pdf_sample = normpdf(x, 2, 1);      % Unguided sampling

% Plot theoretical distributions
plot(x, pdf_theoretical, 'r--', 'LineWidth', 2);
plot(x, pdf_initial, 'Color', [0.7, 0.7, 0.7], ...
     'LineStyle', '--', 'LineWidth', 2);
plot(x, pdf_sample, 'Color', [0.7, 1, 1], ...
     'LineStyle', '--', 'LineWidth', 2);

% Add vertical reference line
xline(0, 'k--', 'LineWidth', 1.5);

% Add labels and legend
legend('Empirical Histogram', 'Theoretical PDF', 'Initial PDF', ...
       'Without Guidance', 'Location', 'northeast');
title('Sampling With Quadratic Guidance');
xlabel('Value');
ylabel('Probability Density');
grid on;
hold off;

% Save figure
fig = gcf;
filename = 'Sample_With_Quadratic_Guidance.png';
resolution_dpi = 1200;
fig.PaperUnits = 'inches';
fig.PaperPosition = [0, 0, 10, 6];
fig.PaperPositionMode = 'manual';
print(fig, filename, '-dpng', ['-r', num2str(resolution_dpi)], '-image');

%% Ornstein-Uhlenbeck Process Simulation with Additional Term
% Simulate forward and reverse processes with additional guidance term

% Parameter settings
theta = 1/2;          % Mean reversion speed
sigma = sqrt(1 - 0.02); % Volatility (results in steady-state variance of 1)
beta = -1;            % Additional guidance term coefficient
T = 1000;             % Total time for forward process
dt = 1;               % Time step size
N = round(T / dt);    % Number of time steps
M = 10000;            % Number of paths

% Initial distribution parameters
mu0 = 2;              % Initial mean
sigma0 = 1;           % Initial standard deviation

% ==== Forward Process Simulation ====
fprintf('Simulating forward process...\n');
X = zeros(M, N + 1);
X(:, 1) = mu0 + sigma0 * randn(M, 1);

% Theoretical distribution parameters over time
t_forward = (0:N) * dt;
mu_t = mu0 * exp(-theta * t_forward);
sigma2_t = sigma0^2 * exp(-2 * theta * t_forward) + ...
           (sigma^2 / (2 * theta)) * (1 - exp(-2 * theta * t_forward));

% Improved Euler-Maruyama method for forward process
for i = 1:N
    dB = sqrt(dt) * randn(M, 1);
    X_half = X(:, i) - 0.5 * theta * X(:, i) * dt + 0.5 * sigma * dB;
    X(:, i + 1) = X(:, i) - theta * X_half * dt + sigma * dB;
end

% ==== Reverse Process Simulation ====
fprintf('Simulating reverse process with beta=%.3f...\n', beta);
Y = zeros(M, N + 1);
Y(:, 1) = X(:, end);  % Start from forward process endpoint

% Reverse time parameters
t_reverse = fliplr(t_forward);
mu_t_rev = mu0 * exp(-theta * t_reverse);
sigma2_t_rev = sigma0^2 * exp(-2 * theta * t_reverse) + ...
               (sigma^2 / (2 * theta)) * (1 - exp(-2 * theta * t_reverse));

% Preallocate score function records
score_records = zeros(M, N + 1);

% Improved reverse process simulation
for i = 1:N
    current_Y = Y(:, i);
    t = t_reverse(i);
    
    % Calculate score function with additional term
    base_score = -(current_Y - mu_t_rev(i)) ./ sigma2_t_rev(i);
    adjusted_score = base_score + beta * current_Y;
    score_records(:, i) = adjusted_score;
    
    % Half-step method for improved accuracy
    Y_half = current_Y + 0.5 * (theta * current_Y + sigma^2 * adjusted_score) * dt;
    adjusted_score_half = -(Y_half - mu_t_rev(i)) ./ sigma2_t_rev(i) + beta * Y_half;
    
    % Update next step
    dW = sqrt(dt) * randn(M, 1);
    Y(:, i + 1) = current_Y + (theta * Y_half + sigma^2 * adjusted_score_half) * dt + sigma * dW;
end

% Plot sample paths
Np = 1;  % Number of paths to plot
sample_paths = randi(M, Np, 1);  % Randomly select path indices

figure;
for i = 1:Np
    plot(t_forward, X(sample_paths(i), :), 'LineWidth', 1);
    hold on;
end

% Add mean path
plot(t_forward, mean(X, 1), 'k--', 'LineWidth', 2);

% Configure plot appearance
xlabel('Forward Time');
ylabel('Value');
title('Forward Process Path Convergence');
legend('Sample Path', 'Mean Path', 'Location', 'best');
grid on;
hold off;

%% Comprehensive Analysis of Ornstein-Uhlenbeck Process
% Detailed analysis with multiple visualization panels

% Parameter settings
theta = 1/2;          % Mean reversion speed
sigma = sqrt(1 - 0.02); % Volatility
beta = -1;            % Additional guidance term coefficient
T = 1000;             % Total time for forward process
dt = 1;               % Time step size
N = round(T / dt);    % Number of time steps
M = 10000;            % Number of paths

% Initial distribution parameters
mu0 = 2;              % Initial mean
sigma0 = 1;           % Initial standard deviation

% ==== Forward Process Simulation ====
fprintf('Simulating forward process...\n');
X = zeros(M, N + 1);
X(:, 1) = mu0 + sigma0 * randn(M, 1);

% Theoretical distribution parameters over time
t_forward = (0:N) * dt;
mu_t = mu0 * exp(-theta * t_forward);
sigma2_t = sigma0^2 * exp(-2 * theta * t_forward) + ...
           (sigma^2 / (2 * theta)) * (1 - exp(-2 * theta * t_forward));

% Improved Euler-Maruyama method for forward process
for i = 1:N
    dB = sqrt(dt) * randn(M, 1);
    X_half = X(:, i) - 0.5 * theta * X(:, i) * dt + 0.5 * sigma * dB;
    X(:, i + 1) = X(:, i) - theta * X_half * dt + sigma * dB;
end

% ==== Reverse Process Simulation ====
fprintf('Simulating reverse process with beta=%.3f...\n', beta);
Y = zeros(M, N + 1);
Y(:, 1) = X(:, end);

% Reverse time parameters
t_reverse = fliplr(t_forward);
mu_t_rev = mu0 * exp(-theta * t_reverse);
sigma2_t_rev = sigma0^2 * exp(-2 * theta * t_reverse) + ...
               (sigma^2 / (2 * theta)) * (1 - exp(-2 * theta * t_reverse));

% Preallocate score function records
score_records = zeros(M, N + 1);

% Improved reverse process simulation
for i = 1:N
    current_Y = Y(:, i);
    t = t_reverse(i);
    
    % Calculate score function with additional term
    base_score = -(current_Y - mu_t_rev(i)) ./ sigma2_t_rev(i);
    adjusted_score = base_score + beta * current_Y;
    score_records(:, i) = adjusted_score;
    
    % Half-step method for improved accuracy
    Y_half = current_Y + 0.5 * (theta * current_Y + sigma^2 * adjusted_score) * dt;
    adjusted_score_half = -(Y_half - mu_t_rev(i)) ./ sigma2_t_rev(i) + beta * Y_half;
    
    % Update next step
    dW = sqrt(dt) * randn(M, 1);
    Y(:, i + 1) = current_Y + (theta * Y_half + sigma^2 * adjusted_score_half) * dt + sigma * dW;
end

% ==== Comprehensive Visualization ====
figure('Position', [50, 50, 1400, 900]);

% 1. Initial distribution vs forward process final state
subplot(3, 3, 1);
histogram(X(:, 1), 'Normalization', 'pdf', 'BinWidth', 0.1, 'FaceAlpha', 0.6);
hold on;
histogram(X(:, end), 'Normalization', 'pdf', 'BinWidth', 0.1, 'FaceAlpha', 0.6);
x = linspace(-4, 4, 200);
plot(x, normpdf(x, mu0, sigma0), 'k', 'LineWidth', 1.5);
plot(x, normpdf(x, 0, 1), 'r', 'LineWidth', 1.5);
title('Forward Process Distribution Evolution');
legend('Initial Samples', 'Final Samples', 'Initial Theory', 'Final Theory');

% 2. Reverse process final state vs initial distribution
subplot(3, 3, 2);
histogram(X(:, 1), 'Normalization', 'pdf', 'BinWidth', 0.1, 'FaceAlpha', 0.6);
hold on;
histogram(Y(:, end), 'Normalization', 'pdf', 'BinWidth', 0.1, 'FaceAlpha', 0.6);
plot(x, normpdf(x, mu0, sigma0), 'k', 'LineWidth', 2);
title('Reverse Process Recovery Performance');
legend('Initial Samples', 'Recovered Samples', 'Theoretical Distribution');

% 3. Score function evolution (single path)
subplot(3, 3, 3);
path_idx = randi(M);
plot(t_reverse(1:50:end), score_records(path_idx, 1:50:end), '.-');
xlabel('Reverse Time');
ylabel('Score Function Value');
title('Single Path Score Function Evolution');

% 4. Score function statistical properties
subplot(3, 3, 4);
shadedErrorBar(t_reverse, mean(score_records, 1), std(score_records, [], 1), 'b');
hold on;
plot(t_reverse, mean(-(Y - mu_t_rev) ./ sigma2_t_rev, 1), 'r', 'LineWidth', 1.5);
xlabel('Reverse Time');
ylabel('Score Function');
title('Score Function Statistical Properties');
legend('Score with Beta Term', 'Base Score');

% 5. Path convergence process
subplot(3, 3, 5);
sample_paths = randi(M, 5, 1);
for i = 1:5
    plot(t_reverse, Y(sample_paths(i), :), 'LineWidth', 1);
    hold on;
end
plot(t_reverse, mean(Y, 1), 'k--', 'LineWidth', 2);
xlabel('Reverse Time');
ylabel('Value');
title('Reverse Path Convergence Process');
legend('Path 1', 'Path 2', 'Path 3', 'Path 4', 'Path 5', 'Mean');

% 6. Mean and variance evolution
subplot(3, 3, 6);
yyaxis left;
plot(t_reverse, mean(Y, 1), 'b', 'LineWidth', 1.5);
ylabel('Mean');
yyaxis right;
plot(t_reverse, var(Y, [], 1), 'r', 'LineWidth', 1.5);
ylabel('Variance');
xlabel('Reverse Time');
title('Reverse Process Moment Evolution');
legend('Mean', 'Variance');

% 7. Q-Q plot of initial vs recovered distributions
subplot(3, 3, 7);
qqplot(X(:, 1), Y(:, end));
title('Q-Q Plot: Initial vs Recovered Distributions');
grid on;

% 8. Relationship between score function and values
subplot(3, 3, 8);
scatter(Y(:, round(N / 2)), score_records(:, round(N / 2)), 5, 'filled');
xlabel('Y Value');
ylabel('Score Function');
title('Mid-Process Score Function vs Values');

% 9. Recovery error distribution
subplot(3, 3, 9);
recovery_error = Y(:, end) - X(:, 1);
histogram(recovery_error, 'Normalization', 'pdf');
title('Recovery Error Distribution');
xlabel('Error Value');
ylabel('Density');

% ==== Statistical Tests ====
fprintf('\n===== Statistical Test Results =====\n');
fprintf('Initial Distribution: Mean=%.4f, Variance=%.4f\n', ...
        mean(X(:, 1)), var(X(:, 1)));
fprintf('Recovered Distribution: Mean=%.4f, Variance=%.4f\n', ...
        mean(Y(:, end)), var(Y(:, end)));

% Kolmogorov-Smirnov test
[h, p] = kstest2(X(:, 1), Y(:, end));
fprintf('\nKS Test: p=%.4f (p>0.05? Cannot reject same distribution: Reject same distribution)\n', p);

% Correlation test
[rho, pval] = corr(X(:, 1), Y(:, end));
fprintf('Correlation between initial and recovered: %.4f (p=%.4f)\n', rho, pval);

% Error analysis
fprintf('Recovery Error: Mean=%.4f, Standard Deviation=%.4f\n', ...
        mean(recovery_error), std(recovery_error));

%% Uniform Distribution Initial Condition Simulation
% Simulate diffusion processes starting from uniform distribution

% Parameter settings
theta = 1;              % Mean reversion speed
sigma = sqrt(2);        % Volatility (results in steady-state variance of 1)
T = 3;                  % Total time for forward process
dt = 0.01;              % Time step size
N = round(T / dt);      % Number of time steps
M = 5000;               % Number of paths

% Uniform distribution parameters (mean=0, variance=1)
a = -sqrt(3);           % Uniform distribution lower bound
b = sqrt(3);            % Uniform distribution upper bound

% ==== Forward Process Simulation ====
fprintf('Simulating forward process...\n');
X = zeros(M, N + 1);
X(:, 1) = a + (b - a) * rand(M, 1);  % Initial uniform distribution

% Forward process simulation
for i = 1:N
    dB = sqrt(dt) * randn(M, 1);
    X(:, i + 1) = X(:, i) - theta * X(:, i) * dt + sigma * dB;
end

% ==== Reverse Process Simulation ====
fprintf('Simulating reverse process...\n');
Y = zeros(M, N + 1);
Y(:, 1) = X(:, end);  % Start from forward process endpoint

% Preallocate score function records
score_records = zeros(M, N + 1);

% Improved reverse process simulation
for i = 1:N
    current_Y = Y(:, i);
    
    % Use improved kernel density estimation for score function
    [score, ~] = improved_ksde(current_Y, 'Bandwidth', 0.2);
    score_records(:, i) = score;
    
    % Reverse SDE: dy = [θy + σ²∇log p_t(y)]dt + σdW
    dW = sqrt(dt) * randn(M, 1);
    drift = (theta * current_Y + sigma^2 * score) * dt;
    Y(:, i + 1) = current_Y + drift + sigma * dW;
end

% Final time step score function estimation
[score_records(:, end), ~] = improved_ksde(Y(:, end), 'Bandwidth', 0.2);

% ==== Results Visualization ====
figure('Position', [100, 100, 1200, 900]);

% Initial distribution
subplot(2, 3, 1);
histogram(X(:, 1), 'Normalization', 'pdf', 'BinWidth', 0.1);
hold on;
x_uni = linspace(a - 1, b + 1, 100);
plot(x_uni, (x_uni >= a & x_uni <= b) / (b - a), 'r', 'LineWidth', 2);
title('Initial Uniform Distribution');
legend('Simulation', 'Theoretical');

% Forward process final state
subplot(2, 3, 2);
histogram(X(:, end), 'Normalization', 'pdf', 'BinWidth', 0.1);
hold on;
x_norm = linspace(-4, 4, 100);
plot(x_norm, normpdf(x_norm, 0, 1), 'r', 'LineWidth', 2);
plot(x_uni, (x_uni >= a & x_uni <= b) / (b - a), 'k--', 'LineWidth', 1);
title('Forward Process Final State');
legend('Simulation', 'Theoretical Normal', 'Initial Reference');

% Reverse process final state
subplot(2, 3, 3);
histogram(Y(:, end), 'Normalization', 'pdf', 'BinWidth', 0.1);
hold on;
plot(x_uni, (x_uni >= a & x_uni <= b) / (b - a), 'r', 'LineWidth', 2);
title('Reverse Process Recovered Distribution');
legend('Simulation', 'Theoretical');

% Score function example (mid-time point)
mid_point = round(N / 2);
subplot(2, 3, 4);
scatter(Y(:, mid_point), score_records(:, mid_point), 5, 'filled');
xlabel('Y Value');
ylabel('Score Function');
title(sprintf('Mid-Process Score Function (t=%.2f)', T / 2));

% Sample paths
subplot(2, 3, 5);
plot(linspace(0, T, N + 1), X(1:5, :)');
hold on;
plot(linspace(T, 0, N + 1), Y(1:5, :)', '--', 'LineWidth', 1.5);
xlabel('Time');
ylabel('Value');
title('Forward (Solid) and Reverse (Dashed) Sample Paths');

% Score function statistical properties
subplot(2, 3, 6);
plot(linspace(T, 0, N + 1), mean(score_records, 1), 'LineWidth', 1.5);
xlabel('Reverse Time');
ylabel('Mean Score Function');
title('Score Function Evolution Over Time');

% ==== Statistical Tests ====
fprintf('\n===== Statistical Test Results =====\n');
fprintf('Initial Distribution: Mean=%.4f, Variance=%.4f\n', ...
        mean(X(:, 1)), var(X(:, 1)));
fprintf('Forward Final State: Mean=%.4f, Variance=%.4f\n', ...
        mean(X(:, end)), var(X(:, end)));
fprintf('Reverse Recovery: Mean=%.4f, Variance=%.4f\n', ...
        mean(Y(:, end)), var(Y(:, end)));

% Uniformity test
[~, p_uni] = kstest((Y(:, end) - a) / (b - a));
fprintf('\nUniformity Test p-value for Recovered Distribution: %.4f\n', p_uni);

% Compare initial and recovered distributions
[h, p] = kstest2(X(:, 1), Y(:, end));
fprintf('KS Test Comparing Initial and Recovered Distributions: p=%.4f\n', p);

%% Improved Kernel Density Estimation for Score Function
function [score, pdf] = improved_ksde(data, varargin)
    % Improved Kernel Density Estimation for Score Function
    % Input:
    %   data - Sample data
    %   varargin - Optional parameters ('Bandwidth', 'Kernel')
    % Output:
    %   score - Estimated score function
    %   pdf - Estimated probability density
    
    % Set default parameters
    params = struct('Bandwidth', [], 'Kernel', 'normal');
    for i = 1:2:length(varargin)
        params.(varargin{i}) = varargin{i + 1};
    end
    
    % Kernel density estimation
    [pdf, xi] = ksdensity(data, data, 'Bandwidth', params.Bandwidth, ...
                         'Kernel', params.Kernel, 'Function', 'pdf');
    
    % Use log density for gradient computation (improved numerical stability)
    log_pdf = log(max(pdf, 1e-100)); % Avoid log(0)
    
    % Sort data for gradient computation
    [sorted_data, idx] = sort(data);
    sorted_log_pdf = log_pdf(idx);
    
    % Compute gradient (using five-point central difference)
    n = length(sorted_data);
    grad_log_p = zeros(size(sorted_data));
    h = diff(sorted_data);
    h = [h; h(end)];
    
    % Interior points (five-point central difference)
    for i = 3:n - 2
        h_avg = mean(h(i - 2:i + 2));
        grad_log_p(i) = (-sorted_log_pdf(i + 2) + 8 * sorted_log_pdf(i + 1) - ...
                         8 * sorted_log_pdf(i - 1) + sorted_log_pdf(i - 2)) / (12 * h_avg);
    end
    
    % Boundary handling (three-point difference)
    % Left boundary
    if n >= 3
        grad_log_p(1) = (-3 * sorted_log_pdf(1) + 4 * sorted_log_pdf(2) - ...
                         sorted_log_pdf(3)) / (2 * h(1));
        grad_log_p(2) = (sorted_log_pdf(3) - sorted_log_pdf(1)) / (h(1) + h(2));
    end
    
    % Right boundary
    if n >= 3
        grad_log_p(end) = (3 * sorted_log_pdf(end) - 4 * sorted_log_pdf(end - 1) + ...
                          sorted_log_pdf(end - 2)) / (2 * h(end));
        grad_log_p(end - 1) = (sorted_log_pdf(end) - sorted_log_pdf(end - 2)) / ...
                             (h(end - 1) + h(end));
    end
    
    % Interpolate back to original order (using shape-preserving interpolation)
    score = interp1(sorted_data, grad_log_p, data, 'pchip', 0);
    
    % Smoothing (using local regression)
    score = smoothdata(score, 'loess', round(0.1 * length(data)));
    
    % Outlier handling
    score(abs(score) > 10) = 0;
    score(isnan(score)) = 0;
end

%% Shaded Error Bar Visualization Function
function shadedErrorBar(x, y, err, varargin)
    % Create shaded error bar plot
    % Input:
    %   x - x-axis values
    %   y - y-axis values (mean)
    %   err - error values (standard deviation)
    %   varargin - line properties
    
    y = y(:)';
    err = err(:)';
    fill([x, fliplr(x)], [y + err, fliplr(y - err)], ...
         [0.8, 0.8, 1], 'EdgeColor', 'none');
    hold on;
    plot(x, y, varargin{:});
end