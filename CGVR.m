function [opt_error_cgvr]=CGVR(Data,w0,lambda,inters,m,b)
opt_error_cgvr=zeros(inters,1);
opt_error_cgvr(1)=compute_function_value(Data, w0, lambda);
n=size(Data,1);
h0=compute_gradient(Data, w0, lambda);
for k=1:inters-1
    miu=compute_gradient(Data, w0, lambda);  
    x0=w0;
    g0=h0;
    d0=-g0;
    for t=1:m
    %M=zeros(size(w0,1),m);
    S=randperm(n,b);
    SDATA=Data(S,:);
    sg0=compute_gradient(SDATA, w0, lambda);
    alpha=Opt_Wolfe1(x0,g0,d0,SDATA,lambda);
    x_new=x0+alpha*d0;
    sg1=compute_gradient(SDATA, x_new, lambda);
    g_new=sg1-sg0+miu;
    %选择�?
    beta1=g_new'*(g_new-g0)/(g0'*g0);
    beta=max(beta1,0);
    %选择�?
%     beta=(norm(g_new)^2)/norm(g0)^2;
    d_new=-g_new+beta*d0;
    g0=g_new;
    d0=d_new;
    x0=x_new;
    end
    h0=g0;
    %选择�?
    w0=x0;
    %选择�?
    %i=randi([1,m]);
    %w0=M(:,i);
    opt_error_cgvr(k+1)=compute_function_value(Data, w0, lambda);
    fprintf('The %d step loss is %f\n',k,opt_error_cgvr(k));
end
end
