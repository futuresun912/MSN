function [W,info] = msn_solve(X,y,W,edges,o)
% Columns are samples. Use the profiled group penalty from Eq. (19).
% A sparse incidence operator replaces all Kronecker and design blocks.
[d,n]=size(X);
features=d-double(o.intercept);
if o.mu==0, edges=zeros(0,2); end
if isempty(edges)
    mult=zeros(1,0); edges=zeros(0,2);
else
    [edges,~,index]=unique(sort(edges,2),'rows');
    mult=accumarray(index,1)';
end
m=size(edges,1);
B=sparse(edges(:,1),1:m,ones(1,m),n,m)-sparse(edges(:,2),1:m,ones(1,m),n,m);
% For t=||group||_p the minimum over alpha is gamma*t^r.
r=o.k*o.p/(o.k+o.p);
a=(o.p*o.lambda2/(o.k*o.lambda1))^(1/(o.k+o.p));
gamma=o.lambda1*a^o.k+o.lambda2/a^o.p;
edgeCost=gamma*o.mu*mult;
rowCost=gamma*(1-o.mu);
% Diagonal dual steps avoid slowing every edge down for a single hub.
% sum_e sigma_e ||v_i-v_j||^2 <= 2 max_i sum_{e~i} sigma_e ||v||^2
% <= .45/tau ||v||^2. The gradient step also satisfies tau*L <= 1.
L=max(full(sum(X.^2,1)))/n;
classification=strcmp(o.task,'classification');
if classification, L=L/4; end
tau=1/max(L,1e-10);
degree=full(sum(abs(B),2));
sigma=.225./(tau*reshape(max(degree(edges(:,1)),degree(edges(:,2))),1,[]));
U=zeros(d,m);
trace=zeros(o.maxIter+1,1);
F=W*B;
[trace(1),res,rows,links]=evaluate(W,F);
change=Inf;
stopped=false;
for it=1:o.maxIter
    % For r<1, linearize the concave outer power with a finite slope at zero.
    if it==1 || (r<1 && mod(it-1,o.reweightEvery)==0)
        rowWeight=rowCost*r*(rows+o.epsilon).^(r-1);
        bound=edgeCost.*(r*(links+o.epsilon).^(r-1));
    end
    V=W-tau*(X.*res+U*B');
    if rowCost>0
        T=V(1:features,:);
        if o.p==2
            V(1:features,:)=T.*max(0,1-tau*rowWeight./max(sqrt(sum(T.^2,2)),realmin));
        else
            V(1:features,:)=sign(T).*max(0,abs(T)-tau*rowWeight);
        end
    end
    G=V*B;
    if m
        U=U+sigma.*(2*G-F);
        if o.p==2
            U=U.*min(1,bound./max(sqrt(sum(U.^2,1)),realmin));
        else
            U=max(-bound,min(bound,U));
        end
    end
    [trace(it+1),res,rows,links]=evaluate(V,G);
    if ~isfinite(trace(it+1)), error('MSN:Numerics','Nonfinite objective. Check data scale.'); end
    change=abs(trace(it+1)-trace(it))/max(abs(trace(it)),eps);
    W=V;
    F=G;
    if it>=max(2,o.minIter) && change<o.tol && ...
            all(abs(diff(trace(it-1:it+1)))<=o.tol*max(abs(trace(it-1:it)),eps))
        stopped=true;
        break
    end
end
info=struct('objective',trace(1:it+1),'iterations',it,'converged',stopped, ...
    'relativeChange',change,'edgeCount',m,'edgeMultiplicity',sum(mult), ...
    'gamma',gamma,'power',r,'rowNorms',rows,'edgeNorms',links);
    function [objective,residual,row,edge]=evaluate(A,D)
        z=sum(X.*A,1);
        if classification
            loss=mean(max(z,0)-y.*z+log1p(exp(-abs(z))));
            residual=(.5+.5*tanh(z/2)-y)/n;
        else
            loss=.5*mean((z-y).^2);
            residual=(z-y)/n;
        end
        if o.p==2
            row=sqrt(sum(A(1:features,:).^2,2));
            edge=sqrt(sum(D.^2,1));
        else
            row=sum(abs(A(1:features,:)),2);
            edge=sum(abs(D),1);
        end
        if r==1
            objective=loss+rowCost*sum(row)+sum(edgeCost.*edge);
        else
            objective=loss+rowCost*sum((row+o.epsilon).^r-o.epsilon^r) ...
                +sum(edgeCost.*((edge+o.epsilon).^r-o.epsilon^r));
        end
    end
end
