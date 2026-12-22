function test_msn_predict()
%TEST_MSN_PREDICT Verify top-K ties, self exclusion and Weber compaction.
X=[-1;1;1;4;6;8];
m=msn_fit(X,X,struct('maxIter',2,'standardize',false,'neighbors',2));
m.Theta(:)=0;
m.bias=[1;5;17;25;31;35];
% Retain the first two tied neighbors, independently of the query block.
Q=repmat([0;1],257,1);
[y,s,A]=msn_predict(m,Q);
expected=repmat([3;11],257,1);
assert(isequal(y,expected) && isequal(s,expected) && isequal(A(2,:)',expected));
m.options.neighbors=1;
assert(isequal(msn_predict(m,Q),repmat([1;5],257,1)));
assert(isempty(msn_predict(m,zeros(0,1))));
% Automatic graph on repeated rows must exclude the actual query index.
o=struct('standardize',false,'neighbors',2,'maxIter',5,'tol',0);
a=msn_fit(X,X,o);
D=(X-X').^2;
D(1:size(D,1)+1:end)=Inf;
[~,I]=sort(D,2);
o.edges=[repmat((1:6)',2,1),reshape(I(:,1:2),[],1)];
b=msn_fit(X,X,o);
assert(norm(a.Theta-b.Theta,'fro')<1e-12 && norm(a.bias-b.bias)<1e-12);
% Mixed batches contain constant, ordinary and coincident-site problems.
% A subset should survive compaction without changing order or results.
m.training=(1:12)';
m.Theta=zeros(1,12);
m.bias=[3;3;3;3;3;2;2;2;-3;7;5;1];
m.options.neighbors=5;
Q=[3;3;3;3;3;8;10;11;10];
[~,s,W]=msn_predict(m,Q);
for j=1:numel(Q)
    [~,v,w]=msn_predict(m,Q(j));
    assert(abs(v-s(j))<1e-11 && norm(w-W(:,j))<1e-11);
end
% A single regression search can reuse an exact neighbor ordering. A new
% feature map, row order or query matrix must invalidate the saved list.
memo=containers.Map('KeyType','char','ValueType','any');
X=[(1:60)',cos(1:60)'];
y=sin(X(:,1));
Q=X(1:8,:);
local=struct('start','local','maxIter',3,'neighbors',2,'localSize',10);
m=msn_fit(X,y,local,memo);
msn_predict(m,Q,memo);
for map={'linear','logscale'}
    o=struct('start','ridge','maxIter',4,'neighbors',2,'map',map{1});
    a=msn_fit(X,y,o,memo); b=msn_fit(X,y,o);
    assert(isequal(a.Theta,b.Theta) && isequal(a.bias,b.bias));
    assert(isequal(msn_predict(a,Q,memo),msn_predict(b,Q)));
    assert(isequal(msn_predict(a,flipud(Q),memo),msn_predict(b,flipud(Q))));
    X=flipud(X);
end
end
