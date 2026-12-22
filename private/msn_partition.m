function [W,info,globalW]=msn_partition(Z,y,o)
% Training-only divide and conquer with a ridge correction (Algorithm 1).
[n,d]=size(Z);
h=o.partitions;
if h>n || ~isequal(size(o.edges),[0 0]) || strcmp(o.start,'components')
    error('MSN:Partition','Partitions need automatic graphs and at least one row per part.');
end
% Farthest-first centers make the partition reproducible without touching RNG.
C=zeros(h,d);
[~,j]=min(sum((Z-mean(Z,1)).^2,2));
dist=Inf(n,1);
for i=1:h
    C(i,:)=Z(j,:);
    dist=min(dist,sum((Z-C(i,:)).^2,2));
    [~,j]=max(dist);
end
idx=zeros(n,1);
for pass=1:50
    prev=idx;
    [err,idx]=min(sum(Z.^2,2)+sum(C.^2,2)'-2*(Z*C'),[],2);
    count=accumarray(idx,1,[h 1]);
    for i=find(count==0)'
        % Move a point from a populated cluster without creating new empties.
        candidates=find(count(idx)>1);
        [~,j]=max(err(candidates));
        row=candidates(j);
        count(idx(row))=count(idx(row))-1;
        idx(row)=i;
        count(i)=1;
    end
    if isequal(idx,prev), break; end
    C=(sparse(idx,1:n,1,h,n)*Z)./count;
end
W=zeros(d+o.intercept,n);
parts=cell(h,1);
for i=1:h
    ix=find(idx==i);
    [Wi,parts{i}]=msn_component(Z(ix,:),y(ix),o);
    W(:,ix)=Wi;
end
f=sum(Z.*W(1:d,:)',2);
if o.intercept, f=f+W(end,:)'; end
if strcmp(o.task,'classification'), f=.5+.5*tanh(f/2); end
o.start='ridge';
o.task='regression';
correction=msn_start(Z,y-f,o,[],[]);
globalW=correction(:,1);
info=struct('partition',idx,'parts',{parts}, ...
    'converged',all(cellfun(@(p)p.converged,parts)));
end
