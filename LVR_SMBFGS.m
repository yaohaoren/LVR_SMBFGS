function [error]=LVR_SMBFGS(Data,max_epochs,w0,b,bH,prob,lambda)
error=zeros(max_epochs,1);
n=size(Data,1);
x0=w0;
epoch_count = 1; 
error(1)=compute_function_value(Data, x0, lambda);
miu=compute_gradient(Data, w0, lambda);
d=length(w0);
I=eye(d);
Ht=I;
k=1;
while epoch_count < max_epochs
    S=randperm(n,b);
    SDATA=Data(S,:);
    sgw=compute_gradient(SDATA, w0, lambda);
    sgx=compute_gradient(SDATA, x0, lambda);
    vk=sgx-sgw+miu;
    d0=-Ht*vk;
    alpha = Improved_Wolfe(x0,vk,d0,SDATA,lambda,k,sgw,miu);
    x_new=x0+alpha*d0;
    st=x_new-x0;
    T=randperm(n,bH);
    TDATA=Data(T,:);
    g_d=compute_gradient(TDATA, x_new, lambda)-compute_gradient(TDATA, x0, lambda);
    yt=g_d+0.06*st;
    sy=yt'*st;
    if sy<1e-12
        sy=1e-12;
    end
%     Ht=I-(yt*st'+st*yt')/(yt'*st)+2*norm(yt)^2*(st*st')/(yt'*st)^2;
    Ht=I-(yt*st'+st*yt')/sy+2*norm(yt)^2*(st*st')/sy^2;
    if rand() < prob
        epoch_count =epoch_count+1;
        w0=x0;
        miu=compute_gradient(Data, w0,lambda);
        error(epoch_count) =compute_function_value(Data, x0, lambda);
        fprintf('The %d step loss is %f\n',epoch_count,error(epoch_count));
    end
    x0=x_new;
    k=k+1;
end
end