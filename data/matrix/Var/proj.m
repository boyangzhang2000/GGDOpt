function x_proj = proj(sample, u)
    % 输入: 
    %   sample: 待投影的向量 (100x1)
    %   u: 上界向量 (100x1), 满足 u_i >= 0 且 sum(u) >= 1
    % 输出:
    %   x_proj: 投影后的向量，满足 0 <= x_proj <= u 且 sum(x_proj) = 1

    % 第一步: 投影到单纯形 (sum(x)=1, x>=0)
    x_simplex = project_to_simplex(sample);

    % 第二步: 裁剪到上界 u
    x_clipped = min(x_simplex, u);

    % 检查是否需要调整
    if abs(sum(x_clipped) - 1) > 1e-10
        % 第三步: 调整以满足 sum(x)=1
        x_proj = adjust_to_constraints(x_clipped, u);
    else
        x_proj = x_clipped;
    end
end

% 辅助函数: 投影到单纯形 (sum(x)=1, x>=0)
function x_simplex = project_to_simplex(y)
    n = length(y);
    u = sort(y, 'descend');
    cumsum_u = cumsum(u);
    rho = find(u .* (1:n)' > (cumsum_u - 1), 1, 'last');
    lambda = (cumsum_u(rho) - 1) / rho;
    x_simplex = max(y - lambda, 0);
end

% 辅助函数: 调整以满足 sum(x)=1 和 x <= u
function x_adjusted = adjust_to_constraints(x, u)
    n = length(x);
    active = x >= u - 1e-10; % 识别是否接近上界的元素
    remaining_mass = 1 - sum(u(active));

    if remaining_mass < 0
        error('无法满足约束: sum(u) < 1');
    end

    % 对未达到上界的部分重新分配质量
    x_adjusted = x;
    inactive = ~active;
    x_adjusted(inactive) = x(inactive) / sum(x(inactive)) * remaining_mass;

    % 确保没有数值误差
    x_adjusted = max(min(x_adjusted, u), 0);
    x_adjusted = x_adjusted / sum(x_adjusted); % 再次归一化
end