function [W,info]=msn_penalty_path(X,y,start,edges,o)
%MSN_PENALTY_PATH Score the untouched, penalized MSN11 candidates.
% All candidates use the same initial coefficients and training graph.
% Count distinct nonzero values within each feature, including the
% optional bias, as a dimension proxy for an approximate AICc score.
n=numel(y);
lambda=o.lambdaGrid;
q=numel(lambda);
score=inf(1,q);
terms=zeros(1,q);
rss=zeros(1,q);
iterations=zeros(1,q);
coarseSteps=zeros(1,q);
floorRSS=max(realmin,eps*sum(y.^2));
best=Inf;
for j=1:q
    o.lambda1=lambda(j);
    o.lambda2=lambda(j);
    [U,a]=msn_solve(X,y,start,edges,o);
    iterations(j)=a.iterations;
    if isfield(a,'coarse'), coarseSteps(j)=a.coarse.iterations; end
    values=sort(U,2);
    terms(j)=nnz(values(:,1))+nnz(values(:,2:end)~=0 & ...
        values(:,2:end)~=values(:,1:end-1));
    rss(j)=sum((sum(U.*X,1)-y).^2);
    df=terms(j)+1; % include the estimated noise variance
    if n>df+1
        score(j)=n*log(max(rss(j),floorRSS)/n)+2*df*n/(n-df-1);
    end
    if score(j)<best
        W=U; info=a; best=score(j); selected=j;
    end
end
if ~isfinite(best)
    error('MSN:Path','No finite AICc score. Try stronger penalties or a single fixed fit.');
end
info.path=struct('lambda',lambda,'terms',terms,'rss',rss,'aicc',score, ...
    'selected',selected,'iterations',iterations,'coarseSteps',coarseSteps);
end
