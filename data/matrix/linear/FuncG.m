function [G,gradG,gradGW,hessGW] = FuncG(x,W,Ind,c_sample,d,n,sample_size)
    G = -(c_sample'*x+d*ones(sample_size,1))';
    if nargout > 1
        if  isempty(Ind) 
            gradG   = [];
            gradGW  = zeros(n,1); 
            hessGW  = zeros(n,1);
        else 
            AInd    = c_sample(:,Ind);    
            gradG   = x.*AInd; 
            hessGW  = AInd*reshape(W(Ind),length(Ind),1);   
            gradGW  = x.*hessGW;  
            hessGW  = diag(hessGW); 
        end
    end  
end

