function test_budget_oracle
% Check the gap against an analytic solution where edge dual gradients on
% inactive slopes are nonzero. Opposite points share a slope, across each
% edge the free slope coordinates differ. By symmetry all free slopes are
% u and biases are b*y. Regularization contributes 2*sqrt(2)*gamma*|u|.
X=[1 0;-1 0;0 1;0 -1];
y=[1;-1;1;-1];
o=struct('anchor',.3,'start','tangent','localBudget',1,'standardize',false,...
    'mu',.5,'neighbors',2,'edges',[1 3;2 4],'tol',0);
for penalty=[.01 .08]
    o.lambda1=penalty; o.lambda2=penalty;
    for stop=[1 4 22 130]
        o.accelerate=stop==22;
        o.maxIter=stop;
        [m,a]=msn_fit(X,y,o);
        support=logical(1-abs(X'));
        assert(isequal(support,m.info.localSupport));
        assert(~nnz(m.Theta(~support)) && ~nnz(a.Theta(~support)));
        eta=o.anchor/2;
        c=4*sqrt(2)*penalty;
        u0=a.Theta(2,1); b0=a.bias(1);
        assert(u0>0);
        u=max(0,u0-c/(4*eta));
        b=(1+4*eta*b0)/(1+4*eta);
        optimum=.5*(b-1)^2+2*eta*((b-b0)^2+(u-u0)^2)+c*u;
        slack=m.info.objective(end)-optimum;
        assert(slack>=-1e-12 && slack<=m.info.gapBound+1e-12);
    end
    assert(norm(m.Theta(:)-u*support(:))<1e-6 && norm(m.bias-b*y)<1e-6);
end
end
