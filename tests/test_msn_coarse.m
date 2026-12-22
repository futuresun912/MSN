function test_msn_coarse()
% Deliberately stall at zero. The graph has two unequal blocks, repeated
% directed links and a bridge. Audit the full loss independently.
X=[1 2;2 -1;-2 1;1 -2;2 3;-1 1;4 1;1 3;-1 2];
g=[1 1 1 1 2 2 2 2 2];
[i,j]=find(triu(g==g',1));
E=[i j;1 5;5 1;1 5;2 3];
y=3*X(:,1)+(g(:)==2).*X(:,2)*2+1;
o=struct('intercept',true,'standardize',false,'start','zero','k',1,'p',1,...
    'tol',1e-6,'maxIter',8,'mu',.35,'lambda1',.001,'lambda2',.004,...
    'edges',E,'epsilon',1e-12);
plain=msn_fit(X,y,o);
assert(~nnz(plain.Theta) && ~isfield(plain.info,'coarse'));
o.coarseIter=110;
[m,w]=msn_fit(X,y,o);
a=m.info; c=a.coarse;
assert(c.accepted && c.blocks==2 && c.bestStep<=c.iterations);
assert(isequal(a.objective(1:end-1),plain.info.objective));
assert(~a.converged && ~a.objectiveStable && ~nnz(w.Theta));
assert(a.objective(end)<a.objective(end-1) && a.edgeMultiplicity==size(E,1));
check_value(m,X,y,E);
% Reversing the edges must preserve multiplicities and the objective.
o.edges=flipud(fliplr(E)); b=msn_fit(X,y,o);
assert(norm(m.Theta-b.Theta,'fro')<1e-10 && norm(m.bias-b.bias)<1e-10);
% No inter-block cost or intercept. Exercise one block, all-zero targets,
% a single retained feature and an isolated vertex.
o.edges=E(1:end-4,:); o.intercept=false;
o.support=2; o.sparseTheta=true;
m=msn_fit(X,3*X(:,2),o);
assert(m.info.coarse.accepted && issparse(m.Theta));
check_value(m,X,3*X(:,2),o.edges);
o.edges=[1 2;1 3;2 3;3 4];
m=msn_fit(X,3*X(:,2),o);
check_value(m,X,3*X(:,2),o.edges);
o.edges=[1 2;1 3;2 3];
m=msn_fit(X(1:3,:),zeros(3,1),o);
assert(~m.info.coarse.accepted && m.info.coarse.blocks==1);
assert(m.info.converged && nnz(m.Theta)==0 && numel(m.info.objective)==m.info.iterations+1);
o.edges=[1 2;2 3];
m=msn_fit(X(1:3,:),y(1:3),o);
assert(~m.info.coarse.accepted && m.info.coarse.iterations==0);
% Reject an inferior coarse point even when the graph contracts.
o=struct('intercept',false,'standardize',false,'start','ridge','k',1,'p',1,...
    'lambda1',1e-9,'lambda2',1e-9,'edges',[1 2;1 3;2 3],'maxIter',150,'coarseIter',40);
m=msn_fit(ones(3,1),[1;5;-3],o);
assert(~m.info.coarse.accepted && m.info.coarse.candidateObjective>m.info.objective(end));
assert(max(m.Theta)-min(m.Theta)>6);
o.k=2; reject(o);
o.k=1; o.mu=0; reject(o);
o.mu=.5; o.edges=zeros(0,2); reject(o);
end

function check_value(m,X,y,E)
o=m.options;
T=full(m.Theta); R=[T;m.bias'];
D=R(:,E(:,1))-R(:,E(:,2));
loss=.5*mean((sum(T'.*X,2)+m.bias-y).^2);
phi=@(t)sqrt(t+o.epsilon)-sqrt(o.epsilon);
value=loss+2*sqrt(o.lambda1*o.lambda2)*...
    ((1-o.mu)*sum(phi(sum(abs(T),2)))+o.mu*sum(phi(sum(abs(D),1))));
assert(abs(value-m.info.objective(end))<1e-10);
s=msn_structure(m,1:m.info.edgeCount);
assert(norm(sum(abs(T(s.columns,:)),2)-m.info.rowNorms)<1e-10);
D=R(:,s.edges(:,1))-R(:,s.edges(:,2));
assert(norm(sum(abs(D),1)-m.info.edgeNorms)<1e-10);
end

function reject(o)
try
    msn_fit(ones(3,1),[1;2;3],o);
    error('Expected rejection.');
catch err
    assert(strcmp(err.identifier,'MSN:Coarse'));
end
end
