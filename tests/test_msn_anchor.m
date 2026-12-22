function test_msn_anchor()
%TEST_MSN_ANCHOR Check a known optimum and the quadratic lower bound.
% The two antipodal solutions have common magnitude u, loss (u-1)^2/2,
% anchored term eta*u^2, and group cost c*abs(u) for a zero anchor.
o=struct('anchor',.1,'standardize',false,'intercept',false,'start','zero', ...
    'edges',[1 2;2 1],'lambda1',.05,'lambda2',.05,'mu',.5);
X=ones(2,1);
y=[1;-1];
eta=o.anchor/2;
c=.1*(sqrt(2)/2+2);
u=(1-c)/(1+2*eta);
optimum=.5*(u-1)^2+eta*u^2+c*u;
for budget=[1 2 5 120]
    o.maxIter=budget;
    a=msn_fit(X,y,o);
    info=a.info;
    suboptimality=info.objective(end)-optimum;
    assert(abs(info.anchorWeight-eta)<1e-12);
    assert(suboptimality>=-1e-12 && suboptimality<=info.gapBound+1e-12);
    assert(~info.converged || (info.objectiveStable && info.relativeGapBound<=1e-4));
end
assert(a.info.converged && norm(a.Theta-u*y')<1e-7);
% Check nonzero starts, both losses, empty graphs and endpoint mixing.
X=reshape(sin(1:240),40,6);
y=X(:,1)-.3*X(:,2)+.1;
for mu=[0 .3 1]
    for cls=[0 1]
        z=y;
        q=struct('anchor',.1,'mu',mu,'maxIter',3);
        if cls, q.task='classification'; z=double(y>0); end
        short=msn_fit(X,z,q);
        q.maxIter=300; q.tol=0;
        long=msn_fit(X,z,q);
        assert(short.info.objective(end)-long.info.objective(end)<=short.info.gapBound+1e-10);
        q.accelerate=true;
        q.maxIter=65;
        fast=msn_fit(X,z,q);
        assert(fast.info.objective(end)-long.info.objective(end)<=fast.info.gapBound+1e-10);
        assert(isfinite(fast.info.relativeGapBound));
    end
end
% A restricted fit must agree with deleting columns, even for sparse text.
for name={'linear','logscale','tfidf'}
    A=abs(X);
    q=struct('support',[6 1 4],'sparseTheta',true,'anchor',.1,'map',name{1});
    m=msn_fit(A,y,q);
    reduced=msn_fit(A(:,[1 4 6]),y,rmfield(q,{'sparseTheta','support'}));
    assert(issparse(m.Theta) && ~nnz(m.Theta([2 3 5],:)));
    assert(isequal(m.transform.columns,[1 4 6]));
    s=msn_predict(m,A);
    A(:,[2 3 5])=1e9;
    assert(isequal(s,msn_predict(m,A)));
    assert(norm(s-msn_predict(reduced,A(:,[1 4 6])))<1e-11);
end
end
