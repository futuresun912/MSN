function [id,dist2] = msn_neighbors(X,Q,k,excludeSelf)
% Exact Euclidean neighbors with deterministic index ties, in query blocks.
n=size(X,1);
m=size(Q,1);
k=min(k,n-double(excludeSelf));
id=zeros(m,k);
dist2=zeros(m,k);
if k==0, return; end
trainNorm=full(sum(X.^2,2))';
block=max(1,min(512,floor(2^21/n)));
for first=1:block:m
    rows=first:min(m,first+block-1);
    A=Q(rows,:);
    D=max(0,full(sum(A.^2,2))+trainNorm-2*full(A*X'));
    if excludeSelf
        D(sub2ind(size(D),1:numel(rows),rows))=Inf;
    end
    [vals,idx]=sort(D,2,'ascend');
    id(rows,:)=idx(:,1:k);
    dist2(rows,:)=vals(:,1:k);
end
end
