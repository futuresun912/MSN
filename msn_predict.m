function [pred,score,local]=msn_predict(model,X,cache)
%MSN_PREDICT Equal-weight K-neighbor Weber inference (paper Section 4.3).
% score is the raw margin or regression output. The optional third output
% holds local coefficients in selected feature order, with bias if used.
% For calibrated regression these outputs include validation shrinkage
% and the chosen interpolation rule. The default is unchanged.
% The optional lookup cache belongs to one invocation of msn_select.
if nargin<3, cache=[]; end
validateattributes(X,{'numeric','logical'},{'real','finite','2d'});
Z=msn_transform(X,model.transform);
o=model.options;
weight=1;
if isfield(model,'calibration'), weight=model.calibration.localWeight; end
n=size(model.training,1);
k=min(n,o.neighbors);
% Every query has the same multiset when k includes all training rows.
% Preserve the neighbor search's overflow check for extreme inputs.
allRows=k==n && ~isempty(Z) && isempty(model.classes);
if allRows
    limit=sqrt(realmax/size(Z,2))/3;
    allRows=max(abs(Z(:)))<limit && max(abs(model.training(:)))<limit;
end
custom=weight>0 && isfield(model,'calibration') && ...
    isfield(model.calibration,'predictor') && ...
    any(strcmp(model.calibration.predictor,{'sites','distance'}));
if custom
    id=[]; dist=[];
    if ~isfield(model.calibration,'gate')
        [id,dist]=msn_query_distances(model.training,Z,k,cache);
    end
elseif ~allRows && weight>0
    id=msn_neighbors(model.training,Z,k,false,cache);
end
% A common query support keeps interpolation and validation shrinkage
% sparse. The anchor is a training location, never the query itself.
limited=isfield(model,'info') && isfield(model.info,'localSupport') && ~isempty(Z);
if limited
    if weight==0 || (allRows && ~custom)
        id=msn_neighbors(model.training,Z,1,false,cache);
    end
    [Z,fixed,anchor]=msn_local_inputs(model,Z,id);
end
T=full(model.Theta(model.transform.columns,:));
if o.intercept
    T=[T;model.bias'];
    Z=[Z,ones(size(Z,1),1)];
end
score=Z*model.globalW;
% The global residual term is common to both endpoints. The third
% output continues to exclude this correction.
if weight<1
    center=mean(T,2);
    pooled=score+Z*center;
    if weight==0
        score=pooled;
        pred=score;
        if nargout>2
            local=repmat(center,1,size(Z,1));
            if limited, local=restrict(local,fixed,anchor); end
        end
        return
    end
end
if nargout>2 && ~custom && ~allRows, local=zeros(size(T,1),size(Z,1)); end
fold=false;
if ~custom && ~allRows && k>=3 && size(Z,1)>=8 && isempty(model.classes) && numel(T)<=2^21
    % A prefix of 17 distinct sites rules out the compressed path.
    if n<=17 || size(unique(T(:,1:17)','rows'),1)<=16
        [S,~,group]=unique(T','rows');
        fold=size(S,1)<=16 && size(S,1)<n;
    end
end
if custom
    if nargout>2
        [part,local]=msn_interpolate(T,Z,model.calibration,id,dist);
    else
        part=msn_interpolate(T,Z,model.calibration,id,dist);
    end
    score=score+part;
elseif allRows
    w=median_point(T,o.weberTol,o.weberIter);
    score=score+Z*w;
    if nargout>2, local=repmat(w,1,size(Z,1)); end
elseif fold
    span=max(1,min(256,floor(2^18/numel(S))));
    for first=1:span:size(Z,1)
        rows=first:min(first+span-1,size(Z,1));
        W=fused_median(S',group,id(rows,:),o);
        score(rows)=score(rows)+sum(Z(rows,:).*W',2);
        if nargout>2, local(:,rows)=W; end
    end
elseif k<=32 && k>1
    % Batch small Weber problems using centered neighbor Gram matrices.
    for first=1:256:size(Z,1)
        rows=first:min(first+255,size(Z,1));
        nb=id(rows,:);
        W=weber_batch(T,nb,o);
        score(rows)=score(rows)+sum(Z(rows,:).*W',2);
        if nargout>2, local(:,rows)=W; end
    end
else
    for i=1:size(Z,1)
        A=T(:,id(i,:));
        w=median_point(A,o.weberTol,o.weberIter);
        score(i)=score(i)+Z(i,:)*w;
        if nargout>2, local(:,i)=w; end
    end
end
if weight<1
    score=weight*score+(1-weight)*pooled;
    if nargout>2, local=weight*local+(1-weight)*center; end
end
if limited && nargout>2, local=restrict(local,fixed,anchor); end
if isempty(model.classes)
    pred=score;
else
    pred=reshape(model.classes(1+(score>=0)),[],1);
end
end

function W=restrict(W,fixed,anchor)
% Fold discarded slopes into the intercept at the nearest training row.
slopes=W(1:end-1,:);
W(end,:)=W(end,:)+sum((slopes.*fixed').*anchor',1);
slopes(fixed')=0;
W(1:end-1,:)=slopes;
end

function w=median_point(A,tol,limit)
% Modified Weiszfeld update at a data site. Centering improves precision.
if size(A,2)==1, w=A(:,1); return; end
offset=mean(A,2);
A=A-offset;
w=zeros(size(offset));
scale=max(sqrt(sum(A.^2,1)));
if scale==0, w=offset; return; end
for j=1:limit
    dist=sqrt(sum((A-w).^2,1));
    hit=dist<=eps(scale)*8;
    if all(hit), break; end
    v=1./dist(~hit);
    step=(A(:,~hit)*v')/sum(v)-w;
    if any(hit)
        residual=norm(step)*sum(v);
        if residual<=sum(hit), break; end
        step=(1-sum(hit)/residual)*step;
    end
    w=w+step;
    if norm(step)<=tol*scale, break; end
end
w=w+offset;
end

function W=weber_batch(T,id,o)
[m,k]=size(id);
G=zeros(k,k,m);
q=zeros(k,m);
% Center a bounded block of neighborhoods once. Keep the original
% dot products so roundoff cannot affect a coincident-site decision.
span=max(1,floor(2^18/(k*size(T,1))));
for first=1:span:m
    cols=first:min(m,first+span-1);
    H=reshape(T(:,id(cols,:)'),size(T,1),k,[]);
    H=H-sum(H,2)./k;
    q(:,cols)=reshape(sum(H.^2,1),k,[]);
    for j=1:numel(cols)
        A=H(:,:,j);
        G(:,:,cols(j))=A'*A;
    end
end
scale=max(q,[],1);
w=ones(k,m)/k;
special=false(1,m);
active=1:m;
done=scale==0;
for it=1:o.weberIter
    if all(done), break; end
    % Compact periodically so a few slow queries do not keep the entire
    % batch alive. Each remaining page has the same arithmetic as before.
    if 2*nnz(done)>=numel(active)
        active=active(~done);
        G=G(:,:,~done);
        q=q(:,~done);
        scale=scale(~done);
        done=false(1,numel(active));
    end
    v=w(:,active);
    b=reshape(sum(G.*reshape(v,1,k,[]),2),k,[]);
    dist=q-2*b+sum(v.*b,1);
    hit=any(dist<=64*eps*scale,1) & ~done;
    special(active(hit))=true;
    done=done | hit;
    dist(:,done)=1;
    u=1./sqrt(dist);
    u=u./sum(u,1);
    u(:,done)=v(:,done);
    delta=u-v;
    norm2=sum(delta.*reshape(sum(G.*reshape(delta,1,k,[]),2),k,[]),1);
    done=done | (norm2<=o.weberTol^2*scale);
    w(:,active)=u;
end
W=zeros(size(T,1),m);
for j=1:m
    A=T(:,id(j,:));
    if special(j)
        W(:,j)=median_point(A,o.weberTol,o.weberIter);
    else
        W(:,j)=A*w(:,j);
    end
end
end

function W=fused_median(S,group,id,o)
% Squared distances are used only in the neighbor search. At inference,
% an exact repeated site contributes its multiplicity to the Weber sum.
[d,h]=size(S);
[m,k]=size(id);
hist=full(sparse(repmat((1:m)',k,1),group(id(:)),1,m,h));
[count,~,back]=unique(hist,'rows');
C=count';
p=size(C,2);
% Center each distinct neighborhood independently. Ignore sites with
% zero mass even in the convergence scale and coincident-site check.
offset=(S*C)/k;
A=S-reshape(offset,d,1,p);
A=reshape(A,d,h*p);
A(:,C(:)==0)=0;
A=reshape(A,d,h,p);
Y=zeros(d,p);
scale=max(sqrt(reshape(sum(A.^2,1),h,p)),[],1);
site=8*eps(scale);
tol=o.weberTol*scale;
done=scale==0;
for i=1:o.weberIter
    if all(done), break; end
    R=A-reshape(Y,d,1,p);
    dist=sqrt(reshape(sum(R.^2,1),h,p));
    hit=dist<=site;
    dist(hit)=Inf;
    weight=C./dist;
    % Modified Weiszfeld rule at a site. If every site coincides with
    % the iterate, the step is zero and the point already minimizes.
    den=sum(weight,1);
    den(den==0)=1;
    force=reshape(sum(R.*reshape(weight,1,h,p),2),d,p);
    if any(hit(:))
        mass=sum(C.*hit,1);
        normF=sqrt(sum(force.^2,1));
        force=force.*max(0,1-mass./max(normF,realmin));
    end
    step=force./den;
    step(:,done)=0;
    Y=Y+step;
    done=done | sqrt(sum(step.^2,1))<=tol;
end
W=offset+Y;
W=W(:,back);
end
