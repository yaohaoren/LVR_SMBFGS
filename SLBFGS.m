function [q] = SLBFGS(Data,w0,lambda,L,inters,m,R,b,bH,eta)
%% 初始�?
q=zeros(inters,1);
r=-1;%记录Hessian对的数量
N=size(Data,1);
n=length(w0);
I=eye(n);
q(1)=compute_function_value(Data, w0, lambda);
%%%储存修正�?
SR=zeros(n,floor(m/L)-2);
YR=SR;
%% 更新
for k=1:inters-1
    miu=compute_gradient(Data, w0, lambda);    
    x0=w0;
    M=zeros(size(w0,1),m);
    for t=1:m
        S=randperm(N,b);
        SDATA=Data(S,:);
        g0=compute_gradient(SDATA,x0,lambda);
        gk=compute_gradient(SDATA,w0,lambda);
        vt=g0-gk+miu;%计算方差减小的梯�?
        if t<=2*L
            d=-vt;
        else
            d=-H*vt;
        end
        x_new=x0+eta*d;
        M(:,t)=x_new;
        x0=x_new;
        if mod(t, L) == 0&&t>=2*L
            r = r + 1;  
            if r>floor(m/L)-2
                 continue
            end 
             index1=r*L+1:(r+1)*L;
             index2=(r+1)*L+1:(r+2)*L;
             ML1=M(:,index1);
             ML2=M(:,index2);
             ur2=sum(ML2,2)/L;
             ur1=sum(ML1,2)/L;
             T=randperm(N,bH);
             TDATA=Data(T,:);
             sr=ur2-ur1;
             yr=hessian_vector_product(ur2, sr, TDATA, lambda);
%              BT=com_hessian(TDATA,ur2,lambda) ;
%              yr=BT*sr;
             SR(:,r+1)=sr;
             YR(:,r+1)=yr;
             H=(sr'*yr/norm(yr)^2)*I;
             m_j=min(r+1,R);
            for j=r-m_j+2:r+1
                s_j=SR(:,j);
                y_j=YR(:,j);
                p=1/(s_j'*y_j);
                A=I-p*s_j*y_j';
                H=A'*H*A+p*(s_j*s_j');
            end
        end
    end
     w0=x0;
     q(k+1)=compute_function_value(Data, w0, lambda);
     fprintf('The %d step loss is %f\n',k, q(k+1));
end
end
           