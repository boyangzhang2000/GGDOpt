function s = rank_one(S)
    [V, D] = eig(S);
    
    [max_eigval, idx] = max(diag(D)); 
    s = sqrt(max_eigval)*V(:, idx);
    
    % outer_product = s * s';
end