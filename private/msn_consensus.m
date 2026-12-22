function [W,c]=msn_consensus(X,y,B,edgeCost,rowCost,o)
%MSN_CONSENSUS Try a fully fused solution of the *unrestricted* MSN22 fit.
% A pooled lasso supplies a candidate only. Its dual must extend to every
% training edge and every feature. Otherwise the caller uses msn_solve.
[d,n]=size(X);
W=[];
c=struct('accepted',false,'newtonSteps',0,'flowSteps',0, ...
    'dualValue',NaN,'gap',Inf,'relativeGap',Inf,'dualScale',NaN);
if n>256 || isempty(B) || d*size(B,2)>2^23, return; end
% Ground the last vertex. A disconnected graph needs a different test.
A=B(1:end-1,:);
if rcond(full(A*A'))<1e-12, return; end
classification=strcmp(o.task,'classification');
[b,c.newtonSteps]=pooled(X,y,rowCost*sqrt(n),o.intercept,classification,o.maxIter);
if isempty(b), return; end
z=b'*X;
if classification
    r=(.5+.5*tanh(z/2)-y)/n;
    loss=mean(max(z,0)-y.*z+log1p(exp(-abs(z))));
else
    r=(z-y)/n;
    loss=.5*mean((z-y).^2);
end
value=loss+rowCost*sqrt(n)*sum(abs(b(1:d-o.intercept)));
% Spend remaining row-ball radius on the centered gradient before routing
% the rest through the graph. This choice only helps construct a witness.
G=X.*r;
avg=mean(G,2);
room=sqrt(max(0,rowCost^2-n*avg.^2));
if o.intercept, room(end)=0; end
H=G-avg;
H=H.*max(0,1-room./max(sqrt(sum(H.^2,2)),realmin));
h=size(A,2);
weight=edgeCost/max(edgeCost);
for i=1:8
    c.flowSteps=i;
    L=full(A*spdiags(weight',0,h,h)*A');
    if rcond(L)<1e-12, return; end
    U=((-H(:,1:n-1)/L)*A).*weight;
    % Reconstruct the loss dual from the bias flow for exact stationarity
    % there. Reconstruct all row duals from the actual edge divergence.
    div=U*B';
    if o.intercept, r=-div(end,:); end
    Q=-(X.*r+div);
    if o.intercept, Q(end,:)=0; end
    load=sqrt(sum(U.^2,1))./edgeCost;
    scale=max([1,max(load),max(sqrt(sum(Q.^2,2)))/rowCost]);
    if ~isfinite(scale), return; end
    alpha=r/(scale*(1+64*eps));
    if classification
        p=y+n*alpha;
        if any(p<0 | p>1), return; end
        dual=-mean(p.*log(max(realmin,p))+(1-p).*log(max(realmin,1-p)));
    else
        dual=-alpha*y'-.5*n*(alpha*alpha');
    end
    if ~isfinite(dual) || dual>value+1e-10*max(1,value), return; end
    gap=max(0,value-dual);
    if gap<c.gap
        c.dualScale=scale;
        c.dualValue=dual;
        c.gap=gap;
        c.relativeGap=gap/max(value,eps);
    end
    if c.relativeGap<=min(o.gapTol,1e-6)
        W=repmat(b,1,n);
        return
    end
    % Shift flow away from saturated edges. No convergence assumption
    % about this search enters the dual lower bound.
    if max(load)<=1, return; end
    weight=weight.*max(.1,min(10,mean(load)./max(load,eps)));
    weight=weight/max(weight);
end
end

function [b,steps]=pooled(X,y,lambda,bias,classification,limit)
% Active orthant Newton on the all-equal subspace. Every iteration
% checks all coordinates, including ones never used in a Newton system.
d=size(X,1);
b=zeros(d,1);
if bias
    b(end)=mean(y);
    if classification, b(end)=log(b(end)/(1-b(end))); end
end
for steps=1:min(limit,300)
    z=b'*X;
    if classification
        p=.5+.5*tanh(z/2);
        g=X*(p-y)'/numel(y);
        weights=p.*(1-p);
    else
        g=X*(z-y)'/numel(y);
        weights=ones(size(y));
    end
    r=sign(g).*max(0,abs(g)-lambda);
    used=b~=0;
    r(used)=g(used)+lambda*sign(b(used));
    if bias, r(end)=g(end); used(end)=true; end
    if max(abs(r))<1e-9, return; end
    q=abs(r); q(used)=-Inf;
    [bad,k]=max(q);
    if bad>1e-9 && bad>10*max([0;abs(r(used))]), used(k)=true; end
    S=find(used);
    if isempty(S) || numel(S)>128, break; end
    M=X(S,:);
    G=((M.*weights)*M')/numel(y);
    if rcond(G)<1e-12, break; end
    v=-(G\r(S));
    a=b(S);
    f=1:numel(S)-bias;
    if any(a(f)==0 & v(f).*g(S(f))>=0), v=-r(S); end
    t=1; flip=a.*v<0;
    if bias, flip(end)=false; end
    if any(flip), t=min(t,min(-a(flip)./v(flip))); end
    base=cost(z,y,classification)+lambda*sum(abs(a(f)));
    for j=1:25
        u=a+t*v;
        u(abs(u)<1e-13)=0;
        val=cost(u'*M,y,classification)+lambda*sum(abs(u(f)));
        if val<=base+1e-4*t*(v'*r(S))+64*eps, break; end
        if j==25, b=[]; return; end
        t=t/2;
    end
    b(S)=u;
end
b=[];
end

function v=cost(z,y,classification)
if classification
    v=mean(max(z,0)-y.*z+log1p(exp(-abs(z))));
else
    v=.5*mean((z-y).^2);
end
end
