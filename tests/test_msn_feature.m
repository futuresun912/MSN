function test_msn_feature()
% Two estimable contrasts. A precise 5% difference must stay separate,
% even if a different coordinate of the same two models agrees.
r=(0:15)';
B=(-1).^floor(r./[1 2 4 8]);
X=repmat(B(:,1:3),2,1);
g=[ones(16,1);2*ones(16,1)];
[i,j]=find(triu(g==g',1));
o=struct('k',1,'p',1,'lambda1',1e-5,'lambda2',1e-5,'coarseIter',90, ...
    'start','zero','standardize',false,'intercept',false,'maxIter',10, ...
    'edges',[i j],'coarseSearch','feature');
y=[B(:,1:3)*[1;2;-3];B(:,1:3)*[1.003;2.1;3]]+.03*[B(:,4);B(:,4)];
m=msn_fit(X,y,o);
q=m.info.coarse.pursuit;
assert(m.info.coarse.accepted && q.contrasts==2);
assert(m.Theta(1,1)==m.Theta(1,end) && m.Theta(1,1)~=0);
assert(m.Theta(2,1)~=m.Theta(2,end) && m.Theta(3,1)*m.Theta(3,end)<0);
assert(q.selected>q.separate && nnz(q.comparisons(:,7))==1);
assert(all(q.comparisons(:,4)<m.options.shareTol) && all(isfinite(q.comparisons(:))));
fixed=o; fixed.coarseSearch='independent';
b=msn_fit(X,y,fixed);
assert(isequal(b.Theta~=0,m.Theta~=0));
% A zero base tolerance excludes every unequal pair.
never=o; never.shareTol=0;
u=msn_fit(X,y,never);
assert(isequal(b.Theta,u.Theta));
% Three models present two compatible adjacent pairs. Complete linkage
% disallows a transitive tie across the incompatible extremes.
X=repmat(B(:,1),3,1);
g=kron((1:3)',ones(16,1));
[i,j]=find(triu(g==g',1));
o.edges=[i j]; o.shareTol=.05;
y=X.*(1+.08*(g-1))+.36*repmat(B(:,4),3,1);
m=msn_fit(X,y,o);
q=m.info.coarse.pursuit;
assert(m.info.coarse.accepted && q.contrasts==3);
assert(nnz(q.comparisons(:,7))==2);
assert(m.Theta(1,1)~=m.Theta(1,end) && numel(unique(m.Theta))==2);
% No same-sign pair can be proposed.
o.edges=o.edges(all(o.edges<=32,2),:);
y=[B(:,1);-B(:,1)]+.03*repmat(B(:,4),2,1);
m=msn_fit(X(1:32,:),y,o);
assert(m.info.coarse.pursuit.contrasts==0);
assert(m.Theta(1,1)*m.Theta(1,end)<0);
end
