function x = Proj(y,rho,cbar,d,n)
    cvx_begin sdp quiet
        variable x(n)
    
        minimize(0.5*sum_square(x-y));
        
        -norminv(rho)*norm(x) - (cbar'*x+d) <=0
    
    cvx_end
end