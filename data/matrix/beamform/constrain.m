function c = constrain(S,Nt,K,hbar,sigmae,gamma,sigmai)

    fenmu = 10000;
    c = zeros(K,1);
    for k=1:K
        fenzi = 0;
        for i=1:fenmu
            e = randn(Nt,1);
            h = hbar(:,k)+sigmae*e;
            interference = 0;
            for j = 1:K
                if j ~= k
                    interference = interference + real(h'*S{j}*h);
                end
            end
            r = (h'*S{k}*h)-gamma*(interference+sigmai^2);
            if r>=0
                fenzi = fenzi + 1;
            end
        end
        c(k) = fenzi/fenmu;
    end


end