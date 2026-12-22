function [model,initial]=msn_fit(X,y,opts,cache)
%MSN_FIT Multi-level sparse network lasso on N rows and D features.
% model = msn_fit(X,y,struct('task','classification')) for binary outcomes.
% Default task is regression. All preprocessing is fitted on X and y only.
% See README.md for the penalty, scaling and optional feature maps.
% For single-partition anchored regression with bias, localBudget caps
% nonzero slopes per model. See benchmarks/local.md for its scope.
% For MSN11 regression, lambdaGrid supplies equal lambda1/lambda2 values.
% Selection uses a training-only approximate AICc. See model.info.path.
% Optional cache is a fresh containers.Map used only within one grid search.
% It holds transformed rows and neighbor lists and is never saved in model.
if nargin<3, opts=struct(); end
if nargin<4, cache=[]; end
o=msn_options(opts);
validateattributes(X,{'numeric','logical'},{'2d','nonempty','real','finite'});
[n,d]=size(X);
validateattributes(y,{'numeric','logical'},{'vector','numel',n,'finite','real'});
y=full(double(y(:)));
classes=[];
if strcmp(o.task,'classification')
    classes=unique(y);
    if numel(classes)~=2, error('MSN:Classes','Two distinct training classes required.'); end
    y=double(y==classes(2));
end
if ~isempty(o.edges)
    validateattributes(o.edges,{'numeric'},{'2d','ncols',2,'integer','>=',1,'<=',n});
    if any(o.edges(:,1)==o.edges(:,2)), error('MSN:Edges','Self loops are not allowed.'); end
end
if ~isempty(o.support)
    validateattributes(o.support,{'numeric'},{'vector','real','integer','positive','<=',d});
    if numel(unique(o.support))~=numel(o.support) || numel(o.support)>o.maxFeatures
        error('MSN:Support','Supply unique indices within the feature budget.');
    end
    o.support=sort(double(o.support(:)'));
    X=X(:,o.support);
end
[Z,t]=msn_transform(X,[],y,o);
if ~isempty(o.support)
    t.columns=o.support;
    t.width=d;
end
if o.partitions>1
    if nargout>1, error('MSN:Initial','Initial output requires a single partition.'); end
    [W,info,globalW]=msn_partition(Z,y,o);
else
    if nargout>1
        [W,info,init]=msn_component(Z,y,o,cache);
    else
        [W,info]=msn_component(Z,y,o,cache);
    end
    globalW=zeros(size(W,1),1);
end
if isfield(info,'path')
    o.lambda1=info.path.lambda(info.path.selected);
    o.lambda2=o.lambda1;
end
model=assemble(W,info);
if nargout>1
    initial=assemble(init,struct('iterations',0));
    if isfield(info,'localSupport'), initial.info.localSupport=info.localSupport; end
end
    function m=assemble(W,info)
        if o.sparseTheta
            % Preserve the original width without a dense zero-padded array.
            theta=sparse(t.columns,1:numel(t.columns),1,d,numel(t.columns)) ...
                *sparse(W(1:numel(t.columns),:));
        else
            theta=zeros(d,n);
            theta(t.columns,:)=W(1:numel(t.columns),:);
        end
        bias=zeros(n,1);
        if o.intercept, bias=W(end,:)'; end
        m=struct('Theta',theta,'bias',bias,'transform',t,'training',Z, ...
            'classes',classes,'globalW',globalW,'options',o,'info',info);
    end
end
