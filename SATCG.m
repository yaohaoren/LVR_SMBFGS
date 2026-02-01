function [opt_error_satcg] =SATCG(Data, t0, lambda, inters, batch_size, eta1,eta2,c,sigma,sigmal)
%% SCG算法实现
opt_error_satcg = zeros(inters,1);
n = size(Data,1);
num_of_bachces = floor(n/batch_size);
perm_idx = randperm(n);
opt_error_satcg(1) = compute_function_value(Data, t0, lambda);%%
%  xita=0.8;
rate=1;
for i=1:inters-1
     x0 = t0;
     g0= compute_gradient(Data, x0, lambda);%%
    if i==1   
        d0 = -g0;
    end
    for j=1:num_of_bachces
        start_index = (j-1)*batch_size + 1;
        index = perm_idx(start_index:(start_index-1)+batch_size);
        SDATA = Data(index,:);%%小批量数据集
        a=0;
        b=1;
         k = 0;
         %%%%线搜索（2.10)
        while k<50
            if compute_function_value(Data(index,:),x0 + rate*d0, lambda) > ...%%原文里取max，第二项rate加平方
                    (compute_function_value(Data(index,:), x0, lambda) + max(c*rate*g0'*d0, -c*rate*norm(g0)^2))%%这里rate可以看作步长，为什么用c
            b=rate;
            rate =(rate+a)/2;
            k=k+1;        
            continue;%%跳过当前迭代，检查下一个步长
            end
            g_new = compute_gradient(SDATA,x0 + rate*d0, lambda)-compute_gradient(SDATA, x0, lambda)+g0;%%后面两个梯度计算为什么不除于指标集大小
            miuj = g_new - g0;
            D=(eta1*norm(d0)*norm(miuj)+norm(g0)^2)+eta2*norm(miuj)*norm(g_new);%%与定义的参数B、O的分母不符,修改！！！
            if D <= 1e-3
            D = 1e-3;
            end
            d_new = -g_new+((g_new'*miuj*d0-d0'*g_new*miuj)/(D));%%更新搜索方向
            if g_new'*d_new+sigma*norm(d_new)^2>-sigmal*norm(g_new)^2%%(2.10)sigma1=sigma2=0.9
                 k=k+1;
                 a=rate;
                 rate=min(2*rate,(b+rate)/2);                 
            continue;
            end
           break;
        end
        
%         fprintf('The buchang is %f\n', ratel);
        x_new = x0+rate*d0;
        g_new = compute_gradient(SDATA, x_new, lambda)-compute_gradient(SDATA, x0, lambda)+g0;
        miuj = g_new-g0;
        D=eta1*norm(d0)*norm(miuj)+norm(g0)^2+eta2*norm(miuj)*norm(g_new);%%将eta3删除了
%         fprintf('The H = %f\n',D);
        d_new = -g_new+((g_new'*miuj*d0-d0'*g_new*miuj)/(D));
        x0 = x_new;
        g0 = g_new;
        d0 = d_new;
    end
    t0 = x0;
    opt_error_satcg(i+1) = compute_function_value(Data, t0, lambda);
    fprintf('The %d step loss is %f\n',i, opt_error_satcg(i));
end


