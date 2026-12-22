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
trainNorm=full(sum(X.^2,2))';
block=max(1,min(512,floor(2^21/n)));
partial=exist('mink','builtin')==5;
for first=1:block:m
    rows=first:min(m,first+block-1);
    A=Q(rows,:);
    D=full(sum(A.^2,2))+trainNorm-2*full(A*X');
    % Overflow would make a true distance indistinguishable from the
    % Inf sentinel used for self exclusion and repeated-min selection.
    if any(~isfinite(D(:)))
        error('MSN:Distance','Nonfinite squared distance. Rescale the input.');
    end
    D=max(0,D);
    if excludeSelf
        D(sub2ind(size(D),1:numel(rows),rows))=Inf;
    end
    if partial
        % MATLAB mink keeps original index order within ties.
        [vals,idx]=mink(D,k,2);
    elseif k<=48 && k<=n/2
        % Small K without mink (Octave). Each min selects the first tie.
        count=numel(rows);
        row=(1:count)';
        idx=zeros(count,k);
        vals=zeros(count,k);
        for j=1:k
            [vals(:,j),idx(:,j)]=min(D,[],2);
            D(row+count*(idx(:,j)-1))=Inf;
        end
    else
        [vals,idx]=sort(D,2,'ascend');
    end
    id(rows,:)=idx(:,1:k);
    if nargout>1 || memo, dist2(rows,:)=vals(:,1:k); end
end
if memo
    cache(key)=struct('X',X,'Q',Q,'id',id,'dist2',dist2);
end
end
