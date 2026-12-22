function test_msn_pursuit()
% Held apart by the observed graph, two groups have one nearly common
% coefficient, a sign change and a feature that appears in one group.
X=repmat(eye(3),12,1);
g=[ones(18,1);2*ones(18,1)];
[i,j]=find(triu(g==g',1)); E=[i j];
U=[1 1.005; 1.4 -1; 0 2];
noise=.03*repmat([1;1;1;-1;-1;-1],6,1);
y=sum(X.*U(:,g)',2)+noise;
o=struct('k',1,'p',1,'start','zero','standardize',false,'intercept',false, ...
    'edges',E,'coarseIter',50,'maxIter',10,'lambda1',1e-4,'lambda2',1e-3, ...
    'coarseGraph','diffusion','coarseSearch','shared');
m=msn_fit(X,y,o);
a=m.info.coarse; p=a.pursuit;
assert(a.accepted && ~m.info.converged && ~m.info.objectiveStable);
assert(a.blocks==2 && p.terms(p.selected)==4 && a.iterations<=o.coarseIter);
assert(p.aicc(p.selected)==min(p.aicc) && all(diff(p.objective(1:p.forward))<0));
assert(abs(p.objective(p.selected)-m.info.objective(end))<1e-12);
assert(m.Theta(1,1)==m.Theta(1,end) && m.Theta(3,1)==0);
assert(m.Theta(1,1)<mean(U(1,:)) && m.Theta(1,1)>.97);
assert(m.Theta(2,1)>1.35 && m.Theta(2,end)<-.95);
check_objective(m,y);
% Requiring an exact match before a merge excludes the noisy pair.
o.shareTol=0;
z=msn_fit(X,y,o);
assert(z.Theta(1,1)~=z.Theta(1,end));
o.shareTol=.1;
o.coarseSearch='independent';
b=msn_fit(X,y,o);
assert(b.info.coarse.accepted && b.Theta(1,1)~=b.Theta(1,end));
check_objective(b,y);
% Reverse the sign in the second group. A common nonzero value would
% erase the signal, even though its magnitude is virtually unchanged.
o.coarseSearch='shared';
U(1,2)=-U(1,2);
z=sum(X.*U(:,g)',2)+noise;
other=msn_fit(X,z,o);
assert(other.Theta(1,1)>.97 && other.Theta(1,end)<-.97);
% Duplicate features, a bias, unequal penalties and repeated bridges.
o.intercept=true; o.edges=[E;1 19;19 1;2 20];
o.sparseTheta=true;
m=msn_fit([X X(:,1) zeros(size(y))],y,o);
assert(m.info.coarse.accepted && issparse(m.Theta));
assert(all(isfinite(m.Theta(:))) && all(m.Theta(5,:)==0));
check_objective(m,y);
o.coarseIter=1;
m=msn_fit(X,y,o);
assert(m.info.coarse.iterations<=1);
o.intercept=false;
m=msn_fit(zeros(size(X)),zeros(size(y)),o);
assert(~m.info.coarse.accepted && m.info.coarse.pursuit.selected==0);
assert(isempty(m.info.coarse.pursuit.objective));
o.coarseIter=0;
try
    msn_fit(X,y,o);
    error('Expected a missing-budget error.');
catch err
    assert(strcmp(err.identifier,'MSN:Search'));
end
end

function check_objective(m,y)
o=m.options; W=full(m.Theta);
fit=sum(W'.*m.training,2)+m.bias;
row=sum(abs(W),2);
if o.intercept, W=[W;m.bias']; end
E=o.edges;
diffs=sum(abs(W(:,E(:,1))-W(:,E(:,2))),1);
penalty=@(u)sum(sqrt(u+m.options.epsilon)-sqrt(m.options.epsilon));
v=.5*mean((fit-y).^2)+2*sqrt(o.lambda1*o.lambda2)* ...
    ((1-o.mu)*penalty(row)+o.mu*penalty(diffs));
assert(abs(v-m.info.objective(end))<1e-11);
assert(v<m.info.coarse.unrestrictedObjective);
end
