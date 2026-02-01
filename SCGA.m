function [error]=SCGA(Data,iters,w0,lambda,batch_size)
error=zeros(iters,1);
error(1)=compute_function_value(Data, w0, lambda);
n=size(Data,1);
d=length(w0);
G_store = zeros(d, n); % Gradient storage matrix

% Step 1: Compute initial full gradient and store
for i=1:n
    datai=Data(i,:);
     G_store(:, i)=compute_gradient(datai,w0,lambda);
end
mu = mean(G_store, 2); % mu_0

% Initialize gradients and direction
g_old = mu;
p = -g_old;

% Main loop
for k = 1:iters-1
    % Step 2: Sample mini-batch
    S = randperm(n, batch_size);
    SDATA=Data(S,:);
    grad_S=compute_gradient(SDATA,w0,lambda);
    alpha = Opt_Wolfe1(w0,grad_S,p,SDATA,lambda);
    w_new = w0 + alpha * p;
    grad_S_new=compute_gradient(SDATA,w_new,lambda);
    mu_S = mean(G_store(:, S), 2);
    g_new = grad_S_new - mu_S + mu;
    beta_FR = (g_new'*g_new) / (g_old'*g_old);
    y_k = g_new - g_old;
    beta_PR = (g_new'*y_k) / (g_old'*g_old);
    % Hybrid beta selection
    if beta_PR < -beta_FR
        beta = -beta_FR;
    elseif abs(beta_PR)<=beta_FR
        beta = beta_PR;
    else
        beta = beta_FR;
    end
    p = -g_new + beta * p;
    for j = 1:length(S)
        idx = S(j);
        dataj=Data(idx,:);
        G_store(:, idx)=compute_gradient(dataj,w_new,lambda);
    end
    mu = mean(G_store, 2);
    
    % Update variables for next iteration
    g_old = g_new;
    w0 = w_new;
    error(k+1)=compute_function_value(Data, w0, lambda);
    fprintf('The %d step loss is %f\n',k,error(k));
end