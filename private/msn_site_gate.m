function gate=msn_site_gate(model)
%MSN_SITE_GATE Optional soft assignment to repeated local models.
% Use training features only. Distinct columns include the intercept.
gate=[];
X=model.training;
[n,d]=size(X);
if n<6 || ~isfield(model.info,'coarse') || ~model.info.coarse.accepted ...
        || model.info.coarse.blocks>16
    return
end
T=[full(model.Theta(model.transform.columns,:));model.bias'];
[~,representative,group]=unique(T','rows');
h=numel(representative);
if h<2 || h>16, return; end
S=sparse(1:n,group,1,n,h);
count=full(sum(S,1));
if any(count<3), return; end
% Normalize columns first. This leaves the variance ratios unchanged.
unit=max(abs(X),[],1);
unit(unit==0)=1;
X=X./unit;
mu=mean(X,1);
X=X-mu;
C=(S'*X)./count';
between=sum(C.^2.*count',1)/(h-1);
within=sum((X-C(group,:)).^2,1)/(n-h);
variance=max(within,eps);
% Positive-part shrinkage suppresses weak group contrasts. The threshold
% is a complexity heuristic, not an F test on these fitted groups.
active=find(between>(1+log(d))*variance);
if isempty(active), return; end
gain=1-(1+log(d))*variance(active)./between(active);
C=C(:,active).*gain;
slope=C./variance(active);
offset=log(count/n)-.5*sum(C.*slope,2)';
gate=struct('representative',representative,'columns',active, ...
    'unit',unit(active),'mu',mu(active),'slope',slope','offset',offset);
end
