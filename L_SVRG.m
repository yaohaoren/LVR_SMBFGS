function [error]=L_SVRG(Data,max_epochs,w0,eta,b,p,lambda)
error=zeros(max_epochs,1);
n=size(Data,1);
x0=w0;
epoch_count = 1; 
error(1)=compute_function_value(Data, x0, lambda);
miu=compute_gradient(Data, w0, lambda);
k=1;
while epoch_count < max_epochs
    S=randperm(n,b);
    SDATA=Data(S,:);
    sgw=compute_gradient(SDATA, w0, lambda);
    sgx=compute_gradient(SDATA, x0, lambda);
    gk=sgx-sgw+miu; 
    x_new=x0-eta*gk;
    if rand() < p
        epoch_count =epoch_count+1;
        w0=x0;
        miu=compute_gradient(Data, w0,lambda);
        error(epoch_count) =compute_function_value(Data, x0, lambda);
        fprintf('The %d step loss is %f\n',epoch_count,error(epoch_count));
    end
    x0=x_new;
    k=k+1;
end