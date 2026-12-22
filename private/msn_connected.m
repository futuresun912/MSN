function W = msn_connected(X,y,o)
%MSN_CONNECTED Ridge or pooled warm start on observed training components.
% Preserve the original per-sample objective and leave edge weights intact.
% The symmetric pattern has a positive diagonal. Its irreducible blocks are
% the connected components, including isolated training rows.
n = size(X,1);
e = double(o.edges);
if isempty(e)
    error('MSN:Graph','Component initialization requires explicit training edges.');
end
A = sparse(e(:,1),e(:,2),1,n,n);
[perm,~,cuts] = dmperm(A+A'+speye(n));
if strcmp(o.start,'pooled')
    if ~strcmp(o.task,'regression') || o.intercept
        error('MSN:Pooled','Pooled initialization needs regression without an intercept.');
    end
    H=spalloc(n,numel(cuts)-1,n);
    for j=1:size(H,2), H(perm(cuts(j):cuts(j+1)-1),j)=1; end
    W=pooled(X,y,H,o.ridge);
    return
end
o.start = 'ridge';
W = zeros(size(X,2)+o.intercept,n);
for c = 1:numel(cuts)-1
    idx = perm(cuts(c):cuts(c+1)-1);
    W(:,idx) = msn_start(X(idx,:),y(idx),o,[],[]);
end
end

function W=pooled(X,y,H,ridge)
% Training-only warm start for small, explicitly connected graphs.
% Tying coefficients within components kills the fusion cost. The remaining
% MSN11 penalty is lambda * sum_j sqrt(sum_c n_c*abs(U_jc) + epsilon),
% with lambda1=lambda2=lambda and mu=.5. Only the initializer is restricted.
[n,d]=size(X);
h=size(H,2);
% One block per component. Avoid an n-by-d-by-h dense temporary.
[~,id]=max(H,[],2);
row=repmat((1:n)',1,d);
col=(full(id)-1)*d+(1:d);
Z=sparse(row(:),col(:),X(:),n,d*h);
counts=full(sum(H,1));
G=Z'*Z/n; z=Z'*y/n;
initial=(G+ridge/n*speye(d*h))\z;
step=1/max(norm(G,1),eps);
[best,coef]=refit(zeros(n,0),y);
support=[];
for lambda=[.02 .01 .005 .002 .001 .0005 .0002]
    u=initial;
    for it=1:1000
        % Proximal gradient on a tangent majorant of the row penalty.
        scale=sqrt(abs(reshape(u,d,h))*counts'+1e-6);
        tau=reshape((.5*lambda*step./scale).*counts,[],1);
        v=u-step*(G*u-z);
        next=sign(v).*max(abs(v)-tau,0);
        change=norm(next-u)/max(1,norm(u));
        u=next;
        if change<=1e-6, break; end
    end
    idx=find(u);
    [cost,a]=refit(Z(:,idx),y);
    if cost<best
        best=cost; support=idx; coef=a;
    end
end
% Stage one removes redundant terms. Stage two also allows pooling a
% coefficient with another of the same sign on the same feature.
B=speye(d*h); B=B(:,support);
for stage=1:2
    while ~isempty(coef)
        winner=best;
        for j=1:numel(coef)
            candidates=0;
            if stage==2
                match=mod(support-support(j),d)==0 & coef*coef(j)>0;
                candidates=[0 reshape(find(match & (1:numel(coef))'>j),1,[])];
            end
            for k=candidates
                M=B;
                if k>0, M(:,k)=M(:,k)+M(:,j); end
                M(:,j)=[];
                [cost,a]=refit(Z*M,y);
                if cost<winner
                    winner=cost; chosen=M; updated=a; removed=j;
                end
            end
        end
        if winner>=best, break; end
        best=winner; B=chosen; coef=updated; support(removed)=[];
    end
end
W=full(reshape(B*coef,d,h)*H');
end

function [cost,a]=refit(Z,y)
% Small-sample corrected AIC includes one parameter for residual variance.
[n,p]=size(Z);
df=p+1; a=zeros(p,1); cost=Inf;
if n<=df+1, return; end
Z=full(Z);
if p && rank(Z)<p, return; end
if p, a=Z\y; end
cost=n*log(max(sum((Z*a-y).^2)/n,eps))+2*df*n/(n-df-1);
end
