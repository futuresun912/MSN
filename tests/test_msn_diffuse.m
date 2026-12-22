function test_msn_diffuse()
% Two dense blocks connected by a triangle. The ordinary triangle rule
% fuses both sides. Walk expansion should retain two distinct blocks.
n=16; g=[ones(8,1);-ones(8,1)];
[i,j]=find(triu(g==g',1));
E=[i j; 1 9;1 10;9 1];
X=ones(n,1); y=2*g;
o=struct('edges',E,'k',1,'p',1,'lambda1',.001,'lambda2',.001,'mu',.5,...
    'maxIter',5,'coarseIter',40,'intercept',false,'standardize',false,...
    'start','zero','epsilon',1e-12);
a=msn_fit(X,y,o);
assert(a.info.coarse.blocks==1 && a.info.coarse.graphSteps==0);
o.coarseGraph='diffusion';
m=msn_fit(X,y,o);
c=m.info.coarse;
assert(c.accepted && c.blocks==2 && c.graphSteps>0 && c.graphSteps<=30);
assert(norm(m.Theta'-y,Inf)<.01 && m.info.objective(end)<a.info.objective(end));
% Self-loops are internal to the walk. The final objective still counts
% every seen edge including the reverse bridge and no extra self-loops.
W=m.Theta;
D=W(:,E(:,1))-W(:,E(:,2));
phi=@(x)sqrt(x+o.epsilon)-sqrt(o.epsilon);
value=.5*mean((W'-y).^2)+.001*(phi(sum(abs(W)))+sum(phi(abs(D))));
assert(abs(value-m.info.objective(end))<1e-10);
assert(m.info.edgeMultiplicity==size(E,1) && m.info.edgeCount==size(E,1)-1);
% An isolated vertex keeps its own walk and block.
m=msn_fit([X;1],[y;0],o);
assert(m.info.coarse.blocks==3 && m.Theta(end)==0);
end
