function test_msn_face()
% Two equal complete components, no links between them. All observations
% have unit design and response two. On the positive symmetric face the
% optimality equation is u-2+lambda*n/(2*sqrt(n*u+epsilon))=0.
n=8; y=2*ones(n,1); X=ones(n,1);
g=[ones(4,1);2*ones(4,1)];
[i,j]=find(triu(g==g',1));
o=struct('intercept',false,'standardize',false,'start','zero','k',1,'p',1,...
    'maxIter',5,'coarseIter',80,'mu',.5,'lambda1',.01,'lambda2',.01, ...
    'edges',[i j],'epsilon',1e-10,'accelerate',true);
m=msn_fit(X,y,o);
c=m.info.coarse;
assert(c.accepted && c.faceSearch && c.faceSteps>0 && c.rankSkips==0);
u=m.Theta(1);
assert(u>1.9 && u<2 && max(abs(m.Theta-u))<1e-11);
assert(abs(u-2+.01*n/(2*sqrt(n*u+o.epsilon)))<1e-6);
val=.5*(u-2)^2+.01*(sqrt(n*u+o.epsilon)-sqrt(o.epsilon));
assert(abs(m.info.objective(end)-val)<1e-11);
% Duplicate active features produce singular principal systems. Keep
% using the proximal path, with no ridge approximation or new penalty.
m=msn_fit([X X zeros(n,1)],y,o);
assert(m.info.coarse.accepted && m.info.coarse.rankSkips>0);
assert(all(isfinite(m.Theta(:))) && ~any(m.Theta(3,:)));
v=m.Theta(1,1);
assert(v>0.9 && max(abs(m.Theta(1,:)-m.Theta(2,:)))<1e-11);
assert(abs(2*v-2+.01*n/(2*sqrt(n*v+o.epsilon)))<1e-6);
% Large systems and connected blocks take the ordinary search.
big=msn_fit([X zeros(n,64)],y,o);
assert(~big.info.coarse.faceSearch && big.info.coarse.blocks==2);
o.edges=[i j;1 5];
bridge=msn_fit(X,y,o);
assert(~bridge.info.coarse.faceSearch && bridge.info.coarse.blocks==2);
end
