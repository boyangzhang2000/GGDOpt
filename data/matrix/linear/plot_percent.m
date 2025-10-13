function plot_percent(f_values,n_iters)

    median_f = median(f_values, 1);
    percentile_25 = prctile(f_values, 25, 1);
    percentile_75 = prctile(f_values, 75, 1);
    
    figure('Position', [100, 100, 800, 600]);
    ite = 1:n_iters;
    
    plot(ite, median_f, 'r--', 'LineWidth', 1.5);
    hold on;
    fill([ite, fliplr(ite)], ...
         [percentile_75, fliplr(percentile_25)], ...
         'r', 'FaceAlpha', 0.2, 'EdgeColor', 'none');
    
    title('Sample error');
    xlabel('Iteration');
    ylabel('Fval');
    legend('median', 'percentile 25-75', 'Location', 'best');
    grid on;
    
    hold on;
    
    

end