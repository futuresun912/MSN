function test_msn_cut()
% Two cliques plus a repeated bridge. Select a response for which the
% restricted optimum has a shared entry, a sign change and a local zero.
X=repmat(sqrt(3)*eye(3),4,1);
g=[ones(6,1);2*ones(6,1)];
[i,j]=find(triu(g==g',1));
E=[i j;1 7;7 1;1 7];
o=struct('k',1,'p',1,'start','zero','intercept',false,'standardize',false, ...
    'mu',.5,'epsilon',1e-6,'lambda1',.001,'lambda2',.001,'edges',E, ...
    'coarseSearch','joint','maxIter',10,'coarseIter',160);
U=[1 1;1 -1;0 1];
rows=6*sum(abs(U),2);
edge=sum(abs(U(:,1)-U(:,2)));
% Loss curvature 1/2 per coordinate. Strictly interior subgradients on
% the zero and tied entries rule out an accidental equality in the data.
r=.5*.001*6./sqrt(rows+o.epsilon);
s=.5*.001*3/sqrt(edge+o.epsilon);
Z=U+2*(r.*[1 1;1 -1;.2 1]+s*[.25;1;-1]*[1 -1]);
y=sum(X.*Z(:,g)',2);
m=msn_fit(X,y,o);
assert(m.info.coarse.accepted && m.info.coarse.joint && m.info.coarse.blocks==2);
assert(m.Theta(1,1)==m.Theta(1,end) && m.Theta(3,1)==0);
assert(max(max(abs(m.Theta-U(:,g))))<1e-5);
val=.5*mean((sum(m.Theta'.*X,2)-y).^2)+ ...
    .001*sum(sqrt(rows+o.epsilon)-sqrt(o.epsilon))+ ...
    .003*(sqrt(edge+o.epsilon)-sqrt(o.epsilon));
assert(abs(m.info.objective(end)-val)<1e-7);
end
