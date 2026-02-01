function res=compute_function_value(Data,w,lambda)
X= Data(:,1:end-1); % 特征矩阵
y= Data(:,end);     % 标签向量
n = size(X, 1);
z = X * w;
yz = y .* z;

% 逻辑回归损失
res = sum(log(1 + exp(-yz))) / n + (lambda/2) * (w'*w);
end