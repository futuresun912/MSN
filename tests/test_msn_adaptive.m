function test_msn_adaptive()
% Two matches within K must split mass evenly. The screened column has
% no influence. A global residual remains outside the coefficient mix.
X=[0 1;0 2;1 3;2 4;3 5;4 6];
o=struct('support',1,'standardize',false,'sparseTheta',true,'neighbors',4, ...
    'maxIter',3,'start','zero');
m=msn_fit(X,zeros(6,1),o);
m.bias=[1;3;-4;5;2;7]; m.globalW=[.5;.25];
V=[0;1;2;3;4;0;1;2;3;4];
z=[2;-4;5;2;7;2;-4;5;2;7];
y=.5*V+.25+.75*z+.25*mean(m.bias);
V=[V 1000*ones(size(V))];
[a,r]=msn_calibrate(m,V,y,'adaptive');
assert(strcmp(r.predictor,'distance') && abs(r.localWeight-.75)<1e-10);
assert(isequal(a.Theta,m.Theta) && isequal(a.bias,m.bias));
[p,s,L]=msn_predict(a,V);
assert(norm(p-y)<1e-10 && isequal(p,s));
assert(norm(s-sum([V(:,1) ones(size(y))].*(L'+m.globalW'),2))<1e-10);
assert(isequaln(a,msn_calibrate(a,V,y,'adaptive')));
b=msn_calibrate(a,V,.5*V(:,1)+.25+mean(m.bias),'adaptive');
assert(b.calibration.localWeight==0 && strcmp(b.calibration.predictor,'mean'));
assert(isempty(msn_predict(a,zeros(0,2))));
% Exact measurements can tie numerically in a Gram matrix despite
% having distinct inputs. Verify order using direct squared distances.
X=1e9+[1;0;3;5];
o.neighbors=1;
b=msn_fit(X,zeros(4,1),o); b.bias=(1:4)';
b.calibration=struct('predictor','distance','distancePower',1,'localWeight',1);
assert(isequal(msn_predict(b,X),b.bias));
% All training rows in each site share a coefficient. With K=N, Weber
% cannot distinguish the two groups, while a training-only gate can.
X=[-ones(6,1);ones(6,1)];
o.neighbors=20;
b=msn_fit([X zeros(size(X))],zeros(12,1),o);
b.bias=3*X;
b.info.coarse=struct('accepted',true,'blocks',2);
V=[.9*X ones(size(X))];
[c,q]=msn_calibrate(b,V,3*X,'adaptive');
assert(strcmp(q.predictor,'sites') && isequal(q.gate.columns,1));
assert(numel(q.gate.representative)==2 && q.calibratedMSE<1e-15);
[p,s,L]=msn_predict(c,V);
assert(norm(p-3*X)<1e-10 && isequal(p,s) && norm(L(end,:)'-p)<1e-10);
assert(isempty(msn_predict(c,zeros(0,2))));
assert(abs(msn_predict(c,V(1,:))-p(1))<1e-10);
d=msn_calibrate(c,V,3*X);
assert(~isfield(d.calibration,'gate'));
% A single fitted site offers no local information.
b.bias(:)=1;
[~,q]=msn_calibrate(b,V,3*X,'adaptive');
assert(strcmp(q.predictor,'mean') && q.candidateGain==0);
end
