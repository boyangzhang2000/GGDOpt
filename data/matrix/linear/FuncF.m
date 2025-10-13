function [objef, gradf, hessf] = FuncF(x,A,b)

    objef = 0.5*x'*A*x+b'*x;
    if  nargout>1
        gradf = A*x+b;
        hessf = A;
    end

end