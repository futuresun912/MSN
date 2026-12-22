function [W,info,initial]=msn_component(Z,y,o)
n=size(Z,1);
explicit=~isempty(o.edges) || isequal(size(o.edges),[0 2]);
k=0;
if ~explicit && o.mu>0, k=o.neighbors; end
if strcmp(o.start,'local'), k=max(k,o.localSize-1); end
[id,dist]=msn_neighbors(Z,Z,k,true);
if explicit
    edges=double(o.edges);
else
    h=min(size(id,2),o.neighbors);
    nn=id(:,1:h);
    edges=[repmat((1:n)',h,1),nn(:)];
end
local=min(o.localSize-1,size(id,2));
if strcmp(o.start,'components')
    W=msn_connected(Z,y,o);
else
    W=msn_start(Z,y,o,id(:,1:local),dist(:,1:local));
end
if nargout>2, initial=W; end
if o.intercept, Z=[Z,ones(n,1)]; end
[W,info]=msn_solve(Z',y',W,edges,o);
end
