function Hv = hessian_vector_product(w, v, Data, lambda)
    % 输入:
    %   w: 当前权重向量 (d x 1)
    %   v: 待乘向量 (d x 1)
    %   X: 特征矩阵 (n x d)
    %   y: 标签向量 (n x 1)
    %   lambda: 正则化参数
    %
    % 输出:
    %   Hv: Hessian-vector product (d x 1)
    X=Data(:,1:end-1);
    y=Data(:,end);

    n = size(X, 1);
    z = X * w;  % 线性预测值 (n x 1)
    sigmoid = 1 ./ (1 + exp(-y .* z));  % sigmoid(-y_i*x_i^T w)
    diag_terms = sigmoid .* (1 - sigmoid);  % Hessian对角系数 (n x 1)
    
    % 计算 Hv = [X^T D X] v + lambda v
    Xv = X * v;  % (n x 1)
    DXv = diag_terms .* Xv;  % D * (X v) (n x 1)
    Hv = (X' * DXv) / n + lambda * v;  % (d x 1)
end