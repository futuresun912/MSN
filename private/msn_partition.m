function [W,info,globalW]=msn_partition(Z,y,o)
% Training-only divide and conquer with a ridge correction (Algorithm 1).
[n,d]=size(Z);
h=o.partitions;
if h>n || ~isequal(size(o.edges),[0 0]) || any(strcmp(o.start,{'components','pooled'}))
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
normZ=sum(Z.^2,2);
for pass=1:50
    prev=idx;
    [err,idx]=min(normZ+sum(C.^2,2)'-2*(Z*C'),[],2);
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
% Use an already open MATLAB pool without starting one implicitly.
% Serial execution remains available without a toolbox and in Octave.
workers=0;
if exist('gcp','file')==2 && ~exist('OCTAVE_VERSION','builtin')
    pool=gcp('nocreate');
    if ~isempty(pool), workers=min(h,pool.NumWorkers); end
end
if workers>1
    [W,parts]=parallel_parts(Z,y,idx,o,workers,@msn_component);
else
    W=zeros(d+o.intercept,n);
    parts=cell(h,1);
    for i=1:h
        ix=find(idx==i);
        [W(:,ix),parts{i}]=msn_component(Z(ix,:),y(ix),o);
    end
end
f=sum(Z.*W(1:d,:)',2);
if o.intercept, f=f+W(end,:)'; end
if strcmp(o.task,'classification'), f=.5+.5*tanh(f/2); end
o.start='ridge';
o.task='regression';
globalW=msn_start(Z,y-f,o,[],[],true);
info=struct('workerLimit',workers,'partition',idx,'parts',{parts}, ...
    'converged',all(cellfun(@(p)p.converged,parts)));
end

function [W,parts]=parallel_parts(Z,y,idx,o,workers,fitPart)
% Resolve the private function on the client before dispatching the jobs.
h=o.partitions;
W=zeros(size(Z,2)+o.intercept,size(Z,1));
parts=cell(h,1);
% Slice inputs before distribution. Do not broadcast the full design.
rows=cell(h,1); inputs=cell(h,1); targets=cell(h,1); weights=cell(h,1);
for i=1:h
    rows{i}=find(idx==i);
    inputs{i}=Z(rows{i},:);
    targets{i}=y(rows{i});
end
parfor (i=1:h,workers)
    [weights{i},parts{i}]=fitPart(inputs{i},targets{i},o);
end
for i=1:h, W(:,rows{i})=weights{i}; end
end
