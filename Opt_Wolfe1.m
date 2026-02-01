function alpha = Opt_Wolfe1(xk,gk,dk,Data,lambda)
% rho = 0.25; 
% sigma = 0.75;
rho=1e-4;
sigma=0.1;
alpha = 1; 
a = 0; 
b = 1; 
k=0;
while k<20
    if compute_function_value(Data,xk + alpha*dk,lambda) <= compute_function_value(Data,xk,lambda) + rho*alpha*gk'*dk
        if abs(compute_gradient(Data,xk + alpha*dk,lambda)'*dk) <= -sigma*gk'*dk
            break;
        else
            a = alpha;
            alpha = 0.5*(a + b);
            k=k+1;
        end
    else
        b = alpha;
        alpha = (alpha+a)/2;
        k=k+1;
    end
end


