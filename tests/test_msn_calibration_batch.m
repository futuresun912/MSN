function test_msn_calibration_batch()
% Compare a wide, multi-block Weber batch with independent query calls.
% The final centering block contains a single query.
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(167,'twister');
n=21; d=1023; k=16; q=33;
X=randn(n,d); V=randn(q,d);
m=msn_fit(X,zeros(n,1),struct('neighbors',k,'maxIter',2, ...
    'standardize',false,'start','zero','sparseTheta',true));
m.Theta=sparse(randn(d,n)/sqrt(d));
m.bias=randn(n,1);
[y,~,L]=msn_predict(m,V);
for i=[1 16 17 32 33]
    [s,~,v]=msn_predict(m,V(i,:));
    assert(abs(y(i)-s)<1e-9 && norm(L(:,i)-v)<1e-9);
end
% The cached mean includes an intercept and a global residual, but no
% excluded inputs. The validation gain SE belongs to the winning blend.
X=randn(23,5);
o=struct('support',[1 3 4],'standardize',false,'maxIter',2, ...
    'neighbors',3,'start','zero','sparseTheta',true);
m=msn_fit(X,zeros(23,1),o);
m.Theta([1 3 4],:)=randn(3,23);
m.bias=randn(23,1); m.globalW=randn(4,1);
V=randn(80,5);
center=m; center.calibration=struct('localWeight',0);
u=msn_predict(center,V);
z=.8*msn_predict(m,V)+.2*u+.03*sin((1:80)');
[c,r]=msn_calibrate(m,V,z,'adaptive');
p=msn_predict(c,V);
assert(r.localWeight>0 && abs(r.meanMSE-mean((u-z).^2))<1e-11);
gain=abs(u-z)-abs(p-z)+((u-z).^2-(p-z).^2)/(sqrt(r.meanMSE)+sqrt(r.calibratedMSE));
assert(abs(r.candidateGain-mean(gain))<1e-10);
assert(abs(r.gainSE-std(gain)/sqrt(numel(z)))<1e-10);
V(:,[2 5])=1e7;
assert(isequaln(c,msn_calibrate(m,V,z,'adaptive')));
end
