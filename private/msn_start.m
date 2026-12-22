function W=msn_start(X,y,o,id,dist2,singleRidge)
% Ridge with an unpenalized constant. Select primal or dual factorization.
[n,d]=size(X);
if strcmp(o.start,'zero')
    W=zeros(d+o.intercept,n);
    return
end
if strcmp(o.task,'classification'), y=4*(y-.5); end
if strcmp(o.start,'tangent')
    if ~o.intercept, error('MSN:Intercept','Tangent initialization needs an intercept.'); end
    % Initialize local affine coefficients with kernel ridge tangents.
    % Neither the kernel nor its coefficients are used at prediction time.
    h2=o.bandwidth^2*d;
    z=sum(X.^2,2);
    K=exp(-max(0,z+z'-2*X*X')/(2*h2));
    a=(K+o.ridge*eye(n))\(y-mean(y));
    b=K*a;
    slope=(K*(X.*a)-X.*b)/h2;
    W=[slope,mean(y)+b-sum(X.*slope,2)]';
elseif strcmp(o.start,'local')
    W=zeros(d+o.intercept,n);
    for i=1:n
        ix=[i,id(i,:)];
        u=[0,dist2(i,:)];
        weight=exp(-u/max(o.bandwidth*u(end),eps));
        W(:,i)=solve(X(ix,:),y(ix),weight',o);
    end
else
    W=solve(X,y,ones(n,1),o);
    % The global residual correction needs a single coefficient vector.
    if nargin<6 || ~singleRidge, W=repmat(W,1,n); end
end
end
function w=solve(X,y,s,o)
if o.intercept
    center=(s'*X)/sum(s);
    avg=s'*y/sum(s);
    X=X-center;
    y=y-avg;
end
X=X.*sqrt(s); y=y.*sqrt(s);
[n,d]=size(X);
if d<=n
    w=(X'*X+o.ridge*eye(d))\(X'*y);
else
    w=X'*((X*X'+o.ridge*eye(n))\y);
end
if o.intercept, w=[w;avg-center*w]; end
end
