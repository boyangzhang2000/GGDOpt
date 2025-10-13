%%
N = 1;
A = eye(N);
b = zeros(N,1);
save("quadratic.mat","A","b")

%%
rng(0);
a = -sqrt(3);   % Lower bound
b = sqrt(3);    % Upper bound
n_samples = 100000; % Number of random samples

% Generate uniformly distributed random numbers
uniform_data = unifrnd(a, b, [n_samples, 1]);

% Compute mean and variance
mean_val = mean(uniform_data);
var_val = var(uniform_data);

% Display results
fprintf('Mean: %.4f\n', mean_val);
fprintf('Variance: %.4f\n', var_val);

% Plot histogram with theoretical PDF
figure;
histogram(uniform_data, 50, 'Normalization', 'pdf', 'FaceColor', [0.7 0.7 0.9]);
hold on;

% Theoretical uniform PDF (constant)
x = linspace(a, b, 1000);
pdf_theoretical = ones(size(x)) / (b - a); % f(x) = 1/(b - a)

% Plot theoretical distribution (red dashed line)
plot(x, pdf_theoretical, 'r--', 'LineWidth', 2);

% Add labels and legend
legend('Empirical Histogram', 'Theoretical PDF', 'Location', 'northeast');
title('Uniform Distribution (Mean=0, Variance=1)');
xlabel('Value');
ylabel('Probability Density');
grid on;
hold off;


T = cell(n_samples, 1);  % Initialize 1000x1 cell array
for i = 1:n_samples
    T{i} = reshape(uniform_data(i), [1, 1, 1]);  % Reshape to 1x1x1
end

% Save to 'matrix.mat'
save('matrix.mat', 'T');