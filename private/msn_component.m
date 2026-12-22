function [W,info,initial]=msn_component(Z,y,o,cache)
if nargin<4, cache=[]; end
n=size(Z,1);
explicit=~isempty(o.edges) || isequal(size(o.edges),[0 2]);
k=0;
if ~explicit && o.mu>0, k=o.neighbors; end
if strcmp(o.start,'local'), k=max(k,o.localSize-1); end
[id,dist]=msn_neighbors(Z,Z,k,true,cache);
if explicit
    edges=double(o.edges);
else
    h=min(size(id,2),o.neighbors);
    nn=id(:,1:h);
    edges=[repmat((1:n)',h,1),nn(:)];
end
local=min(o.localSize-1,size(id,2));
if any(strcmp(o.start,{'components','pooled'}))
    W=msn_connected(Z,y,o);
else
    W=msn_start(Z,y,o,id(:,1:local),dist(:,1:local));
end
% Rank by the RMS change of each initial term over its K neighbors.
% The common divisor sqrt(K) does not affect ordering. Keep the initial affine
% prediction at its own training point when removing a slope.
support=[];
if o.localBudget<size(Z,2)
    budget=o.localBudget;
    if size(id,2)<min(n-1,o.neighbors)
        id=msn_neighbors(Z,Z,o.neighbors,true,cache);
    end
    k=min(size(id,2),o.neighbors);
    radius=zeros(size(Z));
    for j=1:k
        radius=radius+(Z-Z(id(:,j),:)).^2;
    end
    if k==0, radius=ones(size(Z)); end
    [~,index]=sort(abs(W(1:end-1,:)).*sqrt(radius'),1,'descend');
    support=false(size(Z,2),n);
    support(index(1:budget,:)+(0:n-1)*size(Z,2))=true;
    dropped=W(1:end-1,:);
    dropped(support)=0;
    W(end,:)=W(end,:)+sum(Z'.*dropped,1);
    W(1:end-1,:)=W(1:end-1,:).*support;
end
if nargout>2, initial=W; end
if o.intercept, Z=[Z,ones(n,1)]; end
if isempty(o.lambdaGrid)
    [W,info]=msn_solve(Z',y',W,edges,o,support);
else
    [W,info]=msn_penalty_path(Z',y',W,edges,o);
end
end
