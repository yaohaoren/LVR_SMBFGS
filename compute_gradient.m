function res=compute_gradient(Data,w,lambda)
X= Data(:,1:end-1); % 特征矩阵
y= Data(:,end);     % 标签向量
n = size(X, 1);
z = X * w;
yz = y .* z;
sigmoid = 1 ./ (1 + exp(-yz));
res = -X' * (y .* (1 - sigmoid)) / n + lambda * w;
end