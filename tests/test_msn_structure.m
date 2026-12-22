function test_msn_structure()
check_joint_recovery();
% All four MSN22 scale settings have an analytic antipodal solution.
o=struct('standardize',false,'intercept',false,'start','zero', ...
    'mu',.4,'lambda1',.01,'lambda2',.04,'tol',0,'maxIter',150);
edges=[1 2;2 1];
y=[1;-1];
for count=0:2
    o.edges=edges(1:count,:);
    for mode={'none','edges','rows','both'}
        o.fixedAlpha=mode{1};
        edge=any(strcmp(o.fixedAlpha,{'edges','both'}));
        row=any(strcmp(o.fixedAlpha,{'rows','both'}));
        % 0.5*(u-1)^2 + linear*u + quadratic*u^2 for u>=0.
        linear=.04*((~row)*.6*sqrt(2)+(~edge)*.4*2*count);
        quadratic=.04*(row*.6*2+edge*.4*4*count);
        u=max(0,(1-linear)/(1+2*quadratic));
        m=msn_fit([1;1],y,o);
        assert(norm(m.Theta-u*y',Inf)<1e-9);
        value=.5*(u-1)^2+linear*u+quadratic*u*u;
        assert(abs(m.info.objective(end)-value)<1e-10);
        s=msn_structure(m,1:m.info.edgeCount);
        if edge, assert(all(s.edgeScale==1)); end
        if row, assert(all(s.rowScale==1)); end
        if count, assert(s.multiplicity==count); end
    end
end
% Verify row and edge reconstructions separately, including excluded rows.
X=reshape(sin(1:180),30,6); y=X(:,1)-X(:,2);
for p=1:2
    o=struct('p',p,'support',[2 4 6],'maxIter',12,'sparseTheta',true);
    m=msn_fit(X,y,o);
    s=msn_structure(m,[3 1]);
    assert(s.excluded==3 && s.zeroRows+nnz(s.active)==3);
    assert(nnz(m.Theta)+s.zeroEntriesInActive==nnz(s.active)*30);
    assert(norm(diag(s.rowScale)*s.rowBeta-m.Theta,'fro')<1e-11);
    T=[m.Theta;m.bias'];
    e=s.edges(s.edgeIds,:);
    D=T(:,e(:,1))-T(:,e(:,2));
    assert(norm(s.edgeBeta*diag(s.edgeScale(s.edgeIds))-D,'fro')<1e-11);
end
% Exact ties, a constant row and the all-zero solution.
X=[1 1 0;2 2 0;3 3 0;4 4 0];
o=struct('maxFeatures',1,'lambda1',1,'lambda2',1,'edges',[1 2;3 4]);
m=msn_fit(X,zeros(4,1),o);
s=msn_structure(m,1:2);
assert(isequal(s.columns,1) && s.zeroRows==1 && s.excluded==2);
assert(all(s.fused) && nnz(s.edgeBeta)==0 && nnz(s.rowBeta)==0);
% Small regression graph. Two components share one nonzero coefficient.
q=struct('start','pooled','intercept',false,'standardize',false, ...
    'edges',[(1:19)' (2:20)';(21:39)' (22:40)'],'k',1,'p',1, ...
    'lambda1',1e-4,'lambda2',1e-4,'maxIter',10);
Z=repmat([1 0 0;-1 0 0;0 1 0;0 -1 0],10,1);
t=2*Z(:,1)+[Z(1:20,2);-Z(21:40,2)];
[m,w]=msn_fit(Z,t,q);
assert(all(w.Theta(1,:)==w.Theta(1,1)) && abs(w.Theta(1,1)-2)<1e-10);
assert(max(abs(w.Theta(2,:)-[ones(1,20) -ones(1,20)]))<1e-10);
assert(~nnz(w.Theta(3,:)) && m.info.edgeCount==38);
[~,zero]=msn_fit(Z,zeros(40,1),q);
assert(~nnz(zero.Theta));

end

function check_joint_recovery()
% Controlled noiseless mechanism fixture selected for a regression test.
% No component labels are supplied to the fit. The graph is connected.
X=repmat([1 1 1 1;1 -1 1 -1;1 1 -1 -1;1 -1 -1 1],4,1);
g=[ones(1,8),2*ones(1,8)];
W=[2 2;2 -2;0 2;0 0]; T=W(:,g);
y=sum(X.*T',2);
[i,j]=find(triu(g==g',1));
o=struct('intercept',false,'standardize',false,'start','zero','k',1,'p',1,...
    'tol',0,'maxIter',500,'mu',.5,'lambda1',.001,'lambda2',.001,...
    'edges',[i j;1 9],'epsilon',1e-4);
m=msn_fit(X,y,o);
s=msn_structure(m);
assert(s.excluded==0 && s.zeroRows==1 && s.zeroEntriesInActive==8);
assert(isequal(m.Theta~=0,T~=0));
assert(max(abs(m.Theta(:)-T(:)))<.01);
assert(max(m.Theta(1,:))-min(m.Theta(1,:))<1e-3);
assert(min(m.Theta(2,1:8))-max(m.Theta(2,9:16))>3);
end
