function [trS,con] = test_sample(sample_out,Nt,K,hbar,sigmae,gamma,sigmai)
    SS = cell(K,1);
    trS = 0;
    for k=1:K
        SS{k} = sample_out(k,:)'*sample_out(k,:);
        trS = trS + trace(SS{k});
    end
    con = constrain(SS,Nt,K,hbar,sigmae,gamma,sigmai);
end