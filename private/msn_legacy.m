function [model,W,V]=msn_legacy(data,target,hp,boost)
% The original scripts append their own intercept and preprocess features.
X=data.X_train;
V=[];
if isfield(data,'X_val'), V=data.X_val; end
bias=size(X,2)>1 && all(X(:,end)==1);
if bias
    X=X(:,1:end-1);
    if ~isempty(V)
        if ~all(V(:,end)==1), error('MSN:Bias','Expected an appended ones column.'); end
        V=V(:,1:end-1);
    end
end
o=struct('intercept',bias,'standardize',false);
for key={'p','k','lambda1','lambda2','mu'}
    if isfield(hp,key{1}), o.(key{1})=hp.(key{1}); end
end
if isfield(hp,'cla_flag') && hp.cla_flag, o.task='classification'; end
if isfield(hp,'num_K'), o.neighbors=hp.num_K; end
if isfield(hp,'outer_iter_max'), o.maxIter=hp.outer_iter_max; end
if isfield(hp,'absTol'), o.tol=hp.absTol; end
if isfield(hp,'warmup_flag') && ~hp.warmup_flag, o.start='zero'; end
if boost, o.partitions=hp.num_cluster; end
if isfield(hp,'flag_graph') && ~hp.flag_graph
    if boost && hp.num_cluster>1
        error('MSN:Partition','Full legacy graphs require one partition.');
    end
    [i,j]=find(triu(true(size(X,1)),1));
    o.edges=[i j];
end
model=msn_fit(X,target.y_train,o);
W=model.Theta;
if bias, W=[W;model.bias']; end
end
