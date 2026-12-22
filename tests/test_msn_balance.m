function test_msn_balance()
% Grid selection must return one unchanged penalized candidate. Compare
% the score with a direct count of nonzero values in each feature.
n=24; group=[ones(12,1);2*ones(12,1)];
[i,j]=find(triu(group==group',1));
x=(1:n)'; X=[sin(x) cos(x) sin(2*x) x];
y=X(:,1)+.7*X(:,2).*(group==2)+.1*cos(3*x);
o=struct('intercept',true,'standardize',true,'support',[1 2 3],...
    'start','zero','k',1,'p',1,'coarseGraph','diffusion','accelerate',true,...
    'maxIter',10,'coarseIter',70,'edges',[i j],'lambdaGrid',[.002 .01 .002 .1]);
[m,w]=msn_fit(X,y,o);
a=m.info.path;
assert(isequal(a.lambda,[.002 .01 .1]) && ~any(w.Theta(:)));
assert(a.aicc(a.selected)==min(a.aicc) && isfinite(min(a.aicc)));
assert(m.options.lambda1==a.lambda(a.selected) && m.options.lambda2==m.options.lambda1);
o.lambdaGrid=[];
for c=1:numel(a.lambda)
    o.lambda1=a.lambda(c); o.lambda2=a.lambda(c);
    fit=msn_fit(X,y,o);
    T=[fit.Theta(fit.transform.columns,:);fit.bias'];
    terms=0;
    for j=1:size(T,1), terms=terms+nnz(unique(T(j,:))); end
    rss=sum((sum([fit.training ones(n,1)].*T',2)-y).^2);
    assert(terms==a.terms(c) && abs(rss-a.rss(c))<1e-10);
    df=terms+1;
    if df+1<n
        assert(abs(n*log(rss/n)+2*df*n/(n-df-1)-a.aicc(c))<1e-8);
    else
        assert(isinf(a.aicc(c)));
    end
    if c==a.selected
        assert(norm(m.Theta-fit.Theta,'fro')<1e-10);
        assert(norm(m.bias-fit.bias)<1e-10 && isequal(m.info.objective,fit.info.objective));
    end
end
% A tie retains the first candidate. An undefined criterion fails loudly.
o.lambdaGrid=[1 .1];
z=msn_fit(X,zeros(n,1),o);
assert(z.info.path.selected==1 && all(isfinite(z.info.path.aicc)));
reject(@()msn_fit(ones(2,1),zeros(2,1),struct('k',1,'p',1,'lambdaGrid',.01)),'MSN:Path');
reject(@()msn_fit(X,y,struct('lambdaGrid',.01)),'MSN:Path');

% Calibration on a sparse screened model with an intercept and a global
% residual. The three optima cover both endpoints and an interior point.
q=struct('support',[2 4],'standardize',false,'sparseTheta',true,'maxIter',4,'neighbors',1);
m=msn_fit(X,y,q);
m.Theta(:)=0; m.bias=[ones(12,1);-ones(12,1)]; m.globalW=[.1;.3;-.2];
V=X(1:10,:); Z=[V(:,[2 4]) ones(10,1)];
base=Z*m.globalW;
for h=[0 .37 1]
    [b,s]=msn_calibrate(m,V,base+h);
    assert(abs(s.localWeight-h)<1e-10 && s.calibratedMSE<1e-20);
    assert(isequal(m.Theta,b.Theta) && isequaln(m.info,b.info));
    [p,score,L]=msn_predict(b,V);
    assert(norm(p-base-h)<1e-10 && isequal(p,score));
    assert(norm(p-sum(Z.*(L'+b.globalW'),2))<1e-10);
    assert(isempty(msn_predict(b,zeros(0,4))));
end
% Outlier pushes unconstrained least squares to the mean. The other nine
% validation points make the local endpoint the only feasible choice.
[b,s]=msn_calibrate(b,V,base+[ones(9,1);-12]);
assert(s.leastSquaresWeight==0 && abs(s.localWeight-1)<1e-9);
assert(s.calibratedMAE<=s.localMAE && s.calibratedMSE<=s.localMSE+1e-10);
m.bias(:)=0;
[~,s]=msn_calibrate(m,V,base);
assert(s.localWeight==1);
c=msn_fit(X,y>0,struct('task','classification','maxIter',2));
reject(@()msn_calibrate(c,X,y),'MSN:Calibration');
% Replacing the coefficients invalidates the previous validation weight.
o.intercept=false; o.lambdaGrid=[]; o.lambda1=.001; o.lambda2=.001;
a=msn_calibrate(msn_fit(X,y,o),V,base);
u=msn_refit(a,y);
assert(~isfield(u,'calibration'));
end

function reject(f,id)
try
    f();
    error('Expected rejection.');
catch err
    assert(strcmp(err.identifier,id),err.message);
end
end
