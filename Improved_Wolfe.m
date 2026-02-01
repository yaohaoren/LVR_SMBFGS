function alpha = Improved_Wolfe(xk,gk,dk,Data,lambda,k,sg0,miu)
epslion=1e-6;
fk=compute_function_value(Data,xk,lambda);
gd=gk'*dk;
s=epslion*abs(gd);
etak=1/k^2;
sigma=0.9;
deta=0.1;
alpha = 25; 
% alpha=1;
a=0;
b=1;
t=0;
while t<20
    if ~(compute_function_value(Data,xk + alpha*dk,lambda) <= fk +min(s,deta*alpha*gd+etak))
        b = alpha;
        alpha = (alpha+a)/2;
        t=t+1;
        continue;
    end
    sg1=compute_gradient(Data,xk + alpha*dk,lambda);
    g_new=sg1-sg0+miu;
        if ~(g_new'*dk >= sigma*gd)
            a = alpha;
            alpha =min([2*alpha,(b+alpha)/2]); 
            t=t+1;
            continue;
        end
        break;  
end
end


