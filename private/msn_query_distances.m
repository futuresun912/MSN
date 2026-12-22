function [id,dist]=msn_query_distances(X,Z,k,cache)
% Recompute very small squared distances directly to avoid cancellation.
[id,dist]=msn_neighbors(X,Z,k,false,cache);
if isempty(dist), return; end
threshold=16*size(Z,2)*eps(sum(Z.^2,2));
% If even the last selected distance is tiny, cancellation can have
% excluded a closer row. Check the whole training set for those queries.
if size(id,2)<size(X,1)
    for row=find(dist(:,end)<=threshold)'
        [allDist,order]=sort(sum((X-Z(row,:)).^2,2),'ascend');
        id(row,:)=order(1:k)';
        dist(row,:)=allDist(1:k)';
    end
end
q=find(dist<=threshold);
if isempty(q), return; end
span=max(1,floor(2^18/size(X,2)));
for first=1:span:numel(q)
    p=q(first:min(first+span-1,numel(q)));
    row=mod(p-1,size(Z,1))+1;
    dist(p)=sum((Z(row,:)-X(id(p),:)).^2,2);
end
end
