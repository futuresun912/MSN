function [id,dist2] = msn_neighbors(X,Q,k,excludeSelf,cache)
% Exact Euclidean neighbors with deterministic index ties, in query blocks.
n=size(X,1);
m=size(Q,1);
k=min(k,n-double(excludeSelf));
% At most one training and one validation search per current feature map.
% Never reuse an index on different row values, order or support.
memo=nargin>=5 && isa(cache,'containers.Map');
if memo
    if excludeSelf, key='train'; else, key='query'; end
    if isKey(cache,key)
        c=cache(key);
        if size(c.id,2)>=k && isequal(X,c.X) && isequal(Q,c.Q)
            id=c.id(:,1:k);
            if nargout>1, dist2=c.dist2(:,1:k); end
            return
        end
    end
end
id=zeros(m,k);
if nargout>1 || memo, dist2=zeros(m,k); end
if k==0, return; end
% Include the first excluded neighbor to detect ties at the cutoff.
take=min(k+1,n-double(excludeSelf));
trainNorm=full(sum(X.^2,2))';
block=max(1,min(512,floor(2^21/n)));
partial=exist('mink','builtin')==5;
for first=1:block:m
    rows=first:min(m,first+block-1);
    A=Q(rows,:);
    queryNorm=full(sum(A.^2,2));
    D=queryNorm+trainNorm-2*full(A*X');
    % Overflow would make a true distance indistinguishable from the
    % Inf sentinel used for self exclusion and repeated-min selection.
    if any(~isfinite(D(:)))
        error('MSN:Distance','Nonfinite squared distance. Rescale the input.');
    end
    D=max(0,D);
    if excludeSelf
        D(sub2ind(size(D),1:numel(rows),rows))=Inf;
    end
    % The norm identity loses significance for nearly coincident points
    % on a large offset. Correct candidates before ranking, self exclusion
    % stays in effect and cached prefixes remain valid at smaller K.
    scale=16*size(X,2);
    threshold=scale*eps(queryNorm);
    [a,b]=find(D<=threshold);
    if ~isempty(a)
        D(sub2ind(size(D),a,b))=direct(A,X,a,b);
    end
    if partial
        % MATLAB mink keeps original index order within ties.
        [vals,idx]=mink(D,take,2);
    elseif k<=48 && k<=n/2
        % Small K without mink (Octave). Each min selects the first tie.
        count=numel(rows);
        row=(1:count)';
        idx=zeros(count,take);
        vals=zeros(count,take);
        for j=1:take
            [vals(:,j),idx(:,j)]=min(D,[],2);
            D(row+count*(idx(:,j)-1))=Inf;
        end
    else
        [vals,idx]=sort(D,2,'ascend');
    end
    % Matrix-vector and matrix-matrix products may disagree by a few
    % ulps. Check the entire prefix so cache hits at smaller K agree.
    % Recompute only shortlists on rows with a possible nonzero tie.
    if take>1
        next=vals(:,2:take);
        close=diff(vals(:,1:take),1,2)<=scale*eps(max(queryNorm,next));
        risk=find(any(close & next>threshold,2));
        if ~isempty(risk)
            cutoff=vals(risk,k);
            include=D(risk,:)<=cutoff+scale*eps(max(queryNorm(risk),cutoff));
            % Repeated minimum selection has set all chosen cells to Inf.
            include((1:numel(risk))'+numel(risk)*(idx(risk,1:take)-1))=true;
            [a,b]=find(include);
            exact=Inf(size(include));
            exact(sub2ind(size(include),a,b))=direct(A,X,risk(a),b);
            [value,order]=sort(exact,2,'ascend');
            idx(risk,1:k)=order(:,1:k);
            vals(risk,1:k)=value(:,1:k);
        end
    end
    id(rows,:)=idx(:,1:k);
    if nargout>1 || memo, dist2(rows,:)=vals(:,1:k); end
end
if memo
    cache(key)=struct('X',X,'Q',Q,'id',id,'dist2',dist2);
end
end

function out=direct(A,X,a,b)
span=max(1,floor(2^18/size(X,2)));
out=zeros(numel(a),1);
for j=1:span:numel(a)
    part=j:min(j+span-1,numel(a));
    out(part)=sum((A(a(part),:)-X(b(part),:)).^2,2);
end
end
