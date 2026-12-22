function [out,diagnostics]=msn_refit(m,y,share,cut)
%MSN_REFIT Optional AICc post-selection for small MSN11 regression graphs.
% out=msn_refit(m,y) takes a fitted model and its original training targets.
% out=msn_refit(m,y,false) disables cross-component coefficient sharing.
% out=msn_refit(m,y,true,false) uses the graph components without fitted jumps.
% This separate least-squares estimator does not optimize the MSN penalty.
% Use msn_predict(out,Xnew) as usual. The input model is unchanged.
if nargin<3, share=true; end
if nargin<4, cut=true; end
validateattributes(cut,{'logical','numeric'},{'binary','scalar'});
validateattributes(share,{'logical','numeric'},{'binary','scalar'});
o=m.options;
if o.intercept || o.partitions~=1 || o.k~=1 || o.p~=1 || ...
        ~strcmp(o.task,'regression') || ~strcmp(o.map,'linear') || ...
        ~isfield(m.info,'objective') || ~isfield(m.info,'edges') || isempty(m.info.edges)
    error('MSN:Refit','Use a single fitted linear MSN11 regression graph without an intercept.');
end
X=m.training;
[n,d]=size(X);
if n>256 || d>64
    error('MSN:Refit','Subset search supports at most 256 samples and 64 retained features.');
end
validateattributes(y,{'numeric','logical'},{'vector','numel',n,'finite','real'});
y=full(double(y(:)));
cols=m.transform.columns;
W=full(m.Theta(cols,:));
e=m.info.edges;
delta=sqrt(sum((W(:,e(:,1))-W(:,e(:,2))).^2,1));
if cut
    cutoff=max(sqrt(eps)*norm(W,'fro'),4*median(delta));
else
    cutoff=Inf;
end
% Restore links by increasing jump until every local fit has enough
% observations for at least a one-term AICc model.
while true
    keep=delta<=cutoff;
    A=sparse(e(keep,1),e(keep,2),1,n,n);
    [order,~,cuts]=dmperm(A+A'+speye(n));
    if all(diff(cuts)>=4), break; end
    if all(keep)
        error('MSN:Refit','Each training graph component needs at least four observations.');
    end
    cutoff=max(2*cutoff,min(delta(~keep)));
end
h=numel(cuts)-1;
% At most n-3*h active terms. Each column is a fitted coefficient
% and each row of B maps a feature-component pair to that coefficient.
Z=zeros(n,n); B=spalloc(d*h,n,n); id=zeros(1,n); tags=zeros(1,n);
p=0;
for c=1:h
    rows=order(cuts(c):cuts(c+1)-1);
    id(rows)=c;
    support=beam(X(rows,:),y(rows));
    use=p+(1:numel(support));
    if ~isempty(use)
        Z(rows,use)=X(rows,support);
        tags(use)=support;
        B((c-1)*d+support,use)=speye(numel(use));
        p=p+numel(use);
    end
end
Z=Z(:,1:p); B=B(:,1:p); tags=tags(1:p);
[cost,b]=fit(Z,y);
initial=cost;
merges=0;
% Greedily delete a term or impose an equality on two same-sign terms
% for the same feature. Every accepted operation strictly lowers AICc.
while ~isempty(b)
    best=cost; win=0;
    for j=1:numel(b)
        cand=0;
        if share
            match=tags==tags(j) & sign(b')==sign(b(j)) & (1:numel(b))>j;
            cand=[0 reshape(find(match),1,[])];
        end
        for k=cand
            R=Z;
            if k>0, R(:,k)=R(:,k)+R(:,j); end
            R(:,j)=[];
            [v,a]=fit(R,y);
            if v<best
                best=v; win=j; target=k; newZ=R; newb=a;
            end
        end
    end
    if ~win, break; end
    if target>0
        B(:,target)=B(:,target)+B(:,win);
        merges=merges+1;
    end
    B(:,win)=[]; tags(win)=[]; Z=newZ; b=newb; cost=best;
end
U=full(reshape(B*b,d,h));
T=U(:,id);
out=m;
% A validation weight belongs to the old coefficient matrix.
if isfield(out,'calibration'), out=rmfield(out,'calibration'); end
if o.sparseTheta, T=sparse(T); end
out.Theta(cols,:)=T;
diagnostics=struct('allowCut',logical(cut),'allowSharing',logical(share),'component',id,'groups',h, ...
    'cutoff',cutoff,'cutEdges',nnz(~keep),'initialAICc',initial,'aicc',cost, ...
    'initialTerms',p,'terms',numel(b),'merges',merges);
% Keep recomputed structural metadata only. The old objective history,
% stopping flags and any optimization bounds belong to the source fit.
out.info=struct('refit',diagnostics,'edges',e,'edgeCount',size(e,1), ...
    'multiplicity',m.info.multiplicity,'rowNorms',full(sum(abs(T),2)), ...
    'edgeNorms',full(sum(abs(T(:,e(:,1))-T(:,e(:,2))),1)));
end

function support=beam(X,y)
% Keep the best eight distinct supports at each size. The projection
% formula scores all possible one-term additions using one QR per parent.
[n,d]=size(X);
width=8;
scale=sum(X.^2,1);
base=sum(y.^2); best=ic(n,0,base,base);
support=[]; sets=zeros(1,0);
for k=1:min(d,n-3)
    s=size(sets,1); vals=Inf(s,d);
    for j=1:s
        idx=sets(j,:);
        if isempty(idx)
            Y=y; D=X;
        else
            [Q,~]=qr(X(:,idx),0);
            Y=y-Q*(Q'*y);
            D=X-Q*(Q'*X);
        end
        norm2=sum(D.^2,1);
        use=norm2>eps*scale;
        use(idx)=false;
        if ~any(use), continue; end
        vals(j,use)=sum(Y.^2)-(Y'*D(:,use)).^2./norm2(use);
    end
    [vals,order]=sort(vals(:));
    % Every child has at most k possible parents.
    count=min(k*width,nnz(isfinite(vals)));
    if ~count, break; end
    [parent,new]=ind2sub([s,d],order(1:count));
    sets=unique(sort([sets(parent,:),new],2),'rows','stable');
    sets=sets(1:min(width,size(sets,1)),:);
    cost=ic(n,k,vals(1),base);
    if cost<best
        best=cost; support=sets(1,:);
    end
    if vals(1)<=eps*base, break; end
end
end

function [cost,b]=fit(Z,y)
[n,p]=size(Z);
if p, b=Z\y; else, b=zeros(0,1); end
cost=ic(n,p,sum((Z*b-y).^2),sum(y.^2));
end

function v=ic(n,p,rss,base)
% One extra parameter for the residual variance. Floor roundoff-level
% residuals so exact fits tie on data fit and favor the smaller support.
df=p+1;
v=n*log(max([realmin,eps*base/n,rss/n]))+2*df*n/(n-df-1);
end
