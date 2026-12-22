function [pred,score,local]=msn_predict(model,X,cache)
%MSN_PREDICT Equal-weight K-neighbor Weber inference (paper Section 4.3).
% score is the raw margin or regression output. The optional third output
% holds local coefficients in selected feature order, with bias if used.
% The optional lookup cache belongs to one invocation of msn_select.
if nargin<3, cache=[]; end
validateattributes(X,{'numeric','logical'},{'real','finite','2d'});
Z=msn_transform(X,model.transform);
o=model.options;
id=msn_neighbors(model.training,Z,o.neighbors,false,cache);
T=full(model.Theta(model.transform.columns,:));
if o.intercept
    T=[T;model.bias'];
    Z=[Z,ones(size(Z,1),1)];
end
score=Z*model.globalW;
if nargout>2, local=zeros(size(T,1),size(Z,1)); end
k=size(id,2);
if k<=32 && k>1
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
if isempty(model.classes)
    pred=score;
else
    pred=reshape(model.classes(1+(score>=0)),[],1);
end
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
for j=1:m
    A=T(:,id(j,:));
    A=A-sum(A,2)/k;
    G(:,:,j)=A'*A;
    q(:,j)=sum(A.^2,1)';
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
