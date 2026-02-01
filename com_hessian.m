function result=com_hessian(Data,x0,lambda)
n = length(x0);    
% 初始化Hessian矩阵
H = zeros(n);
e=eye(n);
epsilon=1e-4;
for i=1:n
    for j=1:n
        f0=compute_function_value(Data, x0, lambda);
        x1=x0+epsilon*e(i)+epsilon*e(j);
        f1=compute_function_value(Data, x1, lambda);
        x2=x0+epsilon*e(i);
        f2=compute_function_value(Data, x2, lambda);
        x3=x0+epsilon*e(j);
        f3=compute_function_value(Data, x3, lambda);
        H(i,j)=(f1-f2-f3+f0)/epsilon^2;
    end
end
result=H;
end
        