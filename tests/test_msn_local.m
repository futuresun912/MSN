function test_msn_local()
% Check both training and inference budgets, including the calibrated
% mean endpoint. No excluded column may affect the transformed model.
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(317,'twister');
X=randn(36,7); y=X(:,2).*X(:,3)+X(:,5);
V=randn(19,7); v=V(:,2).*V(:,3)+V(:,5);
o=struct('anchor',.2,'support',[2 3 5 6 7],'start','tangent', ...
    'sparseTheta',true,'localBudget',3,'accelerate',true, ...
    'maxIter',200,'neighbors',4);
for k=[4 40]
    o.neighbors=k;
    [m,w]=msn_fit(X,y,o);
    fullOpt=rmfield(o,'localBudget');
    [baseline,start]=msn_fit(X,y,fullOpt);
    assert(~isfield(baseline.info,'localSupport'));
    same=o; same.localBudget=5;
    x=msn_fit(X,y,same);
    assert(isequal(x.Theta,baseline.Theta) && isequal(x.bias,baseline.bias));
    K=m.info.localSupport; cols=m.transform.columns;
    assert(isequal(K,w.info.localSupport) && all(sum(K,1)==3));
    assert(size(unique(K','rows'),1)>1);
    for candidate={m,w}
        T=full(candidate{1}.Theta(cols,:));
        assert(~any(T(~K)));
    end
    shift=sum(w.training.*full(start.Theta(cols,:)-w.Theta(cols,:))',2);
    assert(norm(shift+start.bias-w.bias,Inf)<1e-10);
    assert(m.info.converged && m.info.relativeGapBound<=m.options.gapTol);
    for mode={'classic','adaptive'}
        [b,q]=msn_calibrate(m,V,v,mode{1});
        assert(abs(mean((msn_predict(b,V)-v).^2)-q.calibratedMSE)<1e-10);
        pooled=b; pooled.calibration.localWeight=0;
        for fit={m,w,b,pooled}
            [p,s,L]=msn_predict(fit{1},V);
            assert(isequal(p,s) && all(sum(L(1:end-1,:)~=0,1)<=3));
            Z=(V(:,cols)-m.transform.center)./m.transform.scale;
            assert(norm(sum(Z.*L(1:end-1,:)',2)+L(end,:)'-p,Inf)<1e-10);
            assert(isempty(msn_predict(fit{1},zeros(0,7))));
            Q=V; Q(:,[1 4])=1e7;
            assert(isequal(p,msn_predict(fit{1},Q)));
            for i=[1 5 19]
                [r,~,u]=msn_predict(fit{1},V(i,:));
                assert(abs(r-p(i))<1e-9 && norm(u-L(:,i))<1e-9);
            end
        end
    end
end
% Invalid combinations must not silently disable the cap.
bad=o; bad.anchor=0; reject(X,y,bad);
bad=o; bad.localBudget=1.5; reject(X,y,bad);
bad=o; bad.intercept=false; reject(X,y,bad);
bad=o; bad.task='classification'; reject(X,double(y>0),bad);
bad=o; bad.partitions=2; reject(X,y,bad);
end

function reject(X,y,o)
try
    msn_fit(X,y,o);
catch err
    assert(strcmp(err.identifier,'MSN:Budget'),err.message);
    return
end
error('Expected budget rejection.');
end
