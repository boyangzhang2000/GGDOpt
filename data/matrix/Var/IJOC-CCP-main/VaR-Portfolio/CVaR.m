function [x, time] = CVaR(S, u, alpha, beta, sigma, mu, R, opts)

% fprintf('***************** CVaR ***************** \n');

%% parameter setting
[n, ~] = size(u);
N = size(S,1);

if isfield(opts,'solver')
    solver = opts.solver;
else
    solver = 'gurobi';
end
if isfield(opts,'maxitime')
    maxitime = opts.maxitime;
else
    maxitime = 1800;
end
% if strcmp(solver,'gurobi') == 1
%     %% Model parameters in GUROBI
%     model.A = sparse([ones(1,n) sparse(1,N+1);...
%         sparse(1,n) 1 ones(1,N)/(alpha*N); ...
%         -S -ones(N,1) -speye(N)]);
%     model.lb = [zeros(1,n) -inf zeros(1,N)];
%     model.ub = [u' inf(1,N+1)];
%     model.Q =[beta*sigma sparse(n,N+1); sparse(N+1,n) sparse(N+1,N+1)];
%     model.obj = [-mu zeros(1,N+1)];
%     model.modelsense = 'Min';
%     model.rhs = [1 0 -R*ones(1,N)];
%     sign = ['='];
%     for i=2:(N+2)
%         sign=[sign,'<'];
%     end
%     model.sense = sign;
% 
%     %% Solve the problem using GUROBI
%     params.outputflag = 0;
%     params.timelimit = maxitime;
%     result = gurobi(model, params);
%     x = result.x(1:n);
%     time = result.runtime;
% else
%     %% define variables
%     x = sdpvar(n,1); z = sdpvar(N,1); t = sdpvar(1,1);
% 
%     %% Define constraints
%     Constraints = [ones(n,1)'*x == 1, zeros(n,1) <= x <= u, ...
%         t + ones(N,1)'*z/(alpha*N) <= 0, z >= zeros(N,1)];
%     Constraints = [Constraints, R*ones(N,1)-S*x - t*ones(N,1) <= z];
% 
%     %% Define an objective
%     Objective = beta*x'*sigma*x-mu*x;
% 
%     %% solve by GUROBI solver
%     ops = sdpsettings('solver', solver, 'verbose', 0, 'usex0',0, 'gurobi.timelimit', maxitime);
%     sol = optimize(Constraints, Objective, ops);
%     time = sol.solvertime;
%     x = value(x);
% end

%% 转换为quadprog标准形式
% 变量顺序: [x; t; z] (n + 1 + N 个变量)

% 1. 构造目标函数 H 和 f
% 原目标: beta*x'*sigma*x - mu'*x
% 转换为: 0.5*[x;t;z]' * H * [x;t;z] + f' * [x;t;z]
H = [2*beta*sigma, zeros(n,1), zeros(n,N);
     zeros(1,n), 0, zeros(1,N);
     zeros(N,n), zeros(N,1), zeros(N,N)];
f = [-mu; 0; zeros(N,1)];

% 2. 构造约束条件
% (1) sum(x) = 1
Aeq1 = [ones(1,n), 0, zeros(1,N)];
beq1 = 1;

% (2) t + (1/(alpha*N))*sum(z) <= 0
A2 = [zeros(1,n), 1, (1/(alpha*N))*ones(1,N)];
b2 = 0;

% (3) z >= 0
A3 = [zeros(N,n), zeros(N,1), -eye(N)];
b3 = zeros(N,1);

% (4) R - S*x - t <= z → -S*x - t - z <= -R
A4 = [-S, -ones(N,1), -eye(N)];
b4 = -R*ones(N,1);

% 合并不等式约束
A = [A2; A3; A4];
b = [b2; b3; b4];

% 3. 变量边界
lb = [zeros(n,1); -inf; zeros(N,1)];
ub = [u; inf; inf(N,1)];

% 使用quadprog求解
options = optimoptions('quadprog', 'Display', 'off');

tic;
x_sol = quadprog(H, f, A, b, Aeq1, beq1, lb, ub, [], options);
time = toc;

x = x_sol(1:n);