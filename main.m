clear;
clc;
%% 加载数据集并进行初步处理
% load Adult.mat;
% load Covtype.mat;
% load IJCNN.mat;
% load w8a.mat
% load a9a.mat
% load cod_rna.mat
%  load mnist_2.mat
load mushrooms.mat
% load SUSY.mat
% load w8a_test.mat
% load ijcnn1_test.mat
% load mnist.mat
%%
Data = zeros(size(X,1), size(X,2)+1);
Data(:,1:end-1) = X;
y(y == 0) = -1;
Data(:,end) = y;
n = size(Data,1);
%% 参数初始�?
max_inters=100;
inters=30;
x0_wan = zeros(size(X,2),1);
b=floor(sqrt(n));
m=floor(n/b);
batch_size=b;
bH = 600;
lambda =0.01;
prob=batch_size/n;
eta=0.1;
alpha=0.05;
alpha0=1;%初始线搜索步�?
L=10;
c1=2;c2=5;c=0.0001;sigma =0.9;sigmal=0.9;

%% 汇�??
tic;
% figure;%�?图窗，避免重复叠�?
% lambda_value=[0.1,0.01,0.001,0.0001];
% for i=1:4
%     lambda=lambda_value(i);
[opt_error_smlbfgs]=LVR_SMBFGS(Data,inters,x0_wan,batch_size,bH,prob,lambda);
% [opt_error_lsvrg]=L_SVRG(Data,inters,x0_wan,eta,batch_size,prob,lambda);
% [opt_error_cgvr]=CGVR(Data,x0_wan,lambda,inters,m,batch_size);
% [opt_error_scga] =SCGA(Data,inters,x0_wan,lambda,batch_size);
% [opt_error_slbfgs]=SLBFGS(Data,x0_wan,lambda,L,inters,m,L,batch_size,batch_size,alpha);
% [opt_error_satcg] =SATCG(Data, x0_wan, lambda, inters, batch_size, c1,c2,c,sigma,sigmal);

%%
x=1:inters;
% lsvrg=opt_error_lsvrg-f_star;
smlbfgs=opt_error_smlbfgs(1:inters)-f_star;
% cgvr=opt_error_cgvr-f_star;
% scga=opt_error_scga-f_star;
% slbfgs=opt_error_slbfgs-f_star;
% satcg=opt_error_satcg-f_star;
% semilogy(x,lsvrg, 'LineWidth', 1.5);
% hold on;%用一个就�?
semilogy(x,smlbfgs,'LineWidth', 1.5);
hold on;
% semilogy(x,cgvr,'b', 'LineWidth', 1.5);
% hold on;
% semilogy(x,scga,'k', 'LineWidth', 1.5);
% semilogy(x,slbfgs, 'c','LineWidth', 1.5);
% hold on
% semilogy(x,satcg,'y', 'LineWidth', 1.5);
% hold on;
% end
% legend(strcat('lambda = ', num2str(lambda_value')));

% semilogy(x,cgvr,'k', 'LineWidth', 1.5);
% hold on
% plot(x, opt_error_smlbfgs,'linewidth',1.5,'markersize',3.5);
% hold on;
% plot(x, opt_error_cgvr,'b-','linewidth',1.5,'markersize',3.5);
% hold on;
% plot(x, opt_error_slbfgs,'y','linewidth',1.5,'markersize',3.5);
% hold on;
% plot(x, opt_error_scga,'g','linewidth',1.5,'markersize',3.5);
% plot(x, opt_error_lsvrg,'c','linewidth',1.5,'markersize',3.5);
% plot(x, opt_error_satcg,'k','linewidth',1.5,'markersize',3.5);
% hold on;
% xlabel('Number of effective passes');
% ylabel('fun_error');
% xlim([0,30]);
ylim([1e-12, inf]);
toc;