function test_msn_consensus()
% Analytic full-width MSN22 optima. All eight examples are connected.
x=repmat([-1;1],4,1); X=[x zeros(8,1)]; y=2*x+3;
o=struct('standardize',false,'consensus',true,'lambda1',.04,'lambda2',.04, ...
    'mu',.75,'start','zero','sparseTheta',true);
m=msn_fit(X,y,o);
v=.02*sqrt(8);
obj=.5*v^2+v*(2-v);
assert(m.info.consensus.accepted && m.info.converged && m.info.anchorWeight==0);
assert(m.info.relativeGapBound<=1e-6 && abs(m.info.objective(end)-obj)<1e-10);
assert(abs(m.info.consensus.dualValue-obj)<1e-9);
assert(max(abs(m.Theta(1,:)-(2-v)))<1e-10 && max(abs(m.bias-3))<1e-10);
s=msn_structure(m);
assert(s.excluded==0 && s.zeroRows==1 && all(s.fused));
assert(m.info.edgeMultiplicity==56 && m.info.edgeCount==28);
o.task='classification';
m=msn_fit(X,x>0,o);
u=log((1-v)/v);
assert(m.info.consensus.accepted && max(abs(m.Theta(1,:)-u))<1e-6);
assert(abs(m.info.objective(end)-(-v*log(v)-(1-v)*log1p(-v)))<1e-9);
assert(m.info.relativeGapBound<=1e-6);
% If an edge cannot transmit the required dual, retain the local solver.
o.task='regression'; o.intercept=false; o.mu=.01;
o.edges=[(1:7)' (2:8)']; o.maxIter=25;
m=msn_fit(ones(8,1),x,o);
assert(~m.info.consensus.accepted && m.info.consensus.flowSteps>0);
o.consensus=false;
a=msn_fit(ones(8,1),x,o);
assert(isequal(m.Theta,a.Theta) && isequal(m.info.objective,a.info.objective));
o.consensus=true; o.edges=[1 2;3 4];
m=msn_fit(X,y,o);
assert(~m.info.consensus.accepted && m.info.consensus.flowSteps==0);
o.maxFeatures=1;
try
    msn_fit(X,y,o);
    error('Expected rejection of pre-screened input.');
catch err
    assert(strcmp(err.identifier,'MSN:Consensus'));
end
end
