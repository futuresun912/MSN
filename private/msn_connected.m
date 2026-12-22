function W = msn_connected(X,y,o)
%MSN_CONNECTED Ridge initialization within connected training subgraphs.
% Preserve the original per-sample objective and leave edge weights intact.
% The symmetric pattern has a positive diagonal. Its irreducible blocks are
% the connected components, including isolated training rows.
n = size(X,1);
e = double(o.edges);
if isempty(e)
    error('MSN:Graph','Component initialization requires explicit training edges.');
end
A = sparse(e(:,1),e(:,2),1,n,n);
[perm,~,cuts] = dmperm(A+A'+speye(n));
o.start = 'ridge';
W = zeros(size(X,2)+o.intercept,n);
for c = 1:numel(cuts)-1
    idx = perm(cuts(c):cuts(c+1)-1);
    W(:,idx) = msn_start(X(idx,:),y(idx),o,[],[]);
end
end
