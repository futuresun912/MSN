function test_msn_oracle()
%TEST_MSN_ORACLE Analytic two-sample MSN22 solution with fused neighbors.
% For identical features 1 and targets +/-1, strict convexity and symmetry
% force theta=[u,-u]. The objective is .5*(u-1)^2 plus
% gamma*((1-mu)*sqrt(2) + 2*mu*m)*abs(u) for m directed edges.
% Soft thresholding gives the exact optimum for every tested edge count.
o=struct('standardize',false,'intercept',false,'start','zero', ...
    'neighbors',1,'mu',.5,'lambda1',.05,'lambda2',.05);
X=ones(2,1);
y=[1;-1];
links=[1 2;2 1];
for count=0:2
    o.edges=links(1:count,:);
    model=msn_fit(X,y,o);
    expected=max(0,1-.1*(sqrt(2)/2+count))*[1 -1];
    assert(norm(model.Theta-expected)<1e-10);
    assert(model.info.edgeMultiplicity==count);
    value=.5*(expected(1)-1)^2+.1*(sqrt(2)/2+count)*abs(expected(1));
    assert(abs(model.info.objective(end)-value)<1e-11);
end
% Automatic nearest neighbors must still exclude self when the rows tie.
o.edges=[];
model=msn_fit(X,y,o);
assert(norm(model.Theta-expected)<1e-10 && model.info.edgeMultiplicity==2);
end
