function test_msn_refit()
% Noiseless weak bridge. One coefficient is shared and another is local.
X=repmat([1 1 1 1;1 -1 1 -1;1 1 -1 -1;1 -1 -1 1],4,1);
g=[ones(1,8),2*ones(1,8)];
W=[2 2;2 -2;0 2;0 0]; T=W(:,g);
y=sum(X.*T',2);
[i,j]=find(triu(g==g',1));
o=struct('intercept',false,'standardize',false,'start','zero','k',1,'p',1,...
    'tol',0,'maxIter',500,'mu',.5,'lambda1',.001,'lambda2',.001,...
    'edges',[i j;1 9],'epsilon',1e-4);
m=msn_fit(X,y,o);
[a,q]=msn_refit(m,y);
[b,r]=msn_refit(m,y',false);
[~,base]=msn_refit(m,y,true,false);
assert(base.groups==1 && base.cutEdges==0 && ~base.allowCut);
assert(q.groups==2 && q.cutEdges==1 && q.terms==4 && q.merges==1);
assert(r.groups==2 && r.terms==5 && r.merges==0);
assert(q.aicc<q.initialAICc && q.aicc<r.aicc);
assert(~isfield(a.info,'objective') && isfield(m.info,'objective'));
assert(norm(a.Theta-T,'fro')<1e-10 && norm(b.Theta-T,'fro')<1e-10);
assert(all(a.Theta(1,:)==a.Theta(1,1)));
s=msn_structure(a);
assert(s.zeroRows==1 && s.zeroEntriesInActive==8 && nnz(~s.fused)==1);
% Rank-deficient design, explicit retained columns, sparse output.
Z=[X(:,1),X(:,2),-X(:,2),zeros(16,1)];
o.edges=[i j]; o.maxIter=5; o.support=[2 3 4]; o.sparseTheta=true;
o.standardize=true;
t=2*Z(:,2);
c=msn_fit(Z,t,o);
[u,diag]=msn_refit(c,t);
assert(diag.terms==1 && issparse(u.Theta) && ~nnz(u.Theta([1 4],:)));
assert(norm(msn_predict(u,Z)-t)<1e-10);
c=msn_fit(Z,zeros(16,1),o);
[u,diag]=msn_refit(c,zeros(16,1));
assert(diag.terms==0 && ~nnz(u.Theta) && isfinite(diag.aicc));
% A single large jump should not isolate a singleton from its clique.
c.Theta(2,1)=1;
[~,diag]=msn_refit(c,zeros(16,1));
assert(diag.groups==2 && diag.cutEdges==0);
% Truly disconnected tiny groups cannot run local AICc.
o.edges=[1 2;3 4];
small=msn_fit(Z(1:4,:),t(1:4),o);
reject(small,t(1:4));
reject(a,y);
o.intercept=true;
reject(msn_fit(Z(1:4,:),t(1:4),o),t(1:4));
end

function reject(m,y)
try
    msn_refit(m,y);
    error('Expected rejection.');
catch err
    assert(strcmp(err.identifier,'MSN:Refit'));
end
end
