function test_msn_distances()
% A large translation should preserve the nearest training row, including
% its self-excluded training graph and the order of tied rows in a cache.
X=[1;0;3;5];
o=struct('start','zero','standardize',false,'neighbors',1,'maxIter',3);
a=msn_fit(X,zeros(4,1),o);
X=X+1e9;
b=msn_fit(X,zeros(4,1),o);
assert(isequal(a.info.edges,b.info.edges));
assert(isequal(a.info.multiplicity,b.info.multiplicity));
b.bias=(1:4)';
b.options.neighbors=3;
memo=containers.Map('KeyType','char','ValueType','any');
msn_predict(b,X,memo);
b.options.neighbors=1;
assert(isequal(msn_predict(b,X,memo),b.bias) && isequal(msn_predict(b,X(2)),2));
% Only part of each row is close to the query. The last two training
% points coincide. Keep stable input order even across query blocks.
X=[0 0;1 1;2000 2000;9 9;9 9]+[1e9 -1e9];
a=msn_fit(X,zeros(5,1),o);
a.bias=(1:5)';
Q=repmat(X([1 2 5],:),180,1);
assert(isequal(msn_predict(a,Q),repmat([1;2;4],180,1)));
% The interpolation step needs both neighbor indices and distances.
% Check the selected squared distances in the cache against direct sums.
a.options.neighbors=4;
msn_predict(a,Q,memo);
q=memo('query');
for row=[1 2 3 512 513 540]
    [d,order]=sort(sum((X-Q(row,:)).^2,2));
    assert(isequal(q.id(row,:),order(1:4)'));
    assert(isequal(q.dist2(row,:),d(1:4)'));
end
% A nonzero tie straddles the cutoff. BLAS may round products of a
% single query differently from a block. Compare to direct differences.
X=3*[0 1 0 1 0 0 1;0 1 1 0 0 0 1;1 1 0 0 1 0 0;0 1 1 1 1 1 1; ...
     1 0 1 0 1 0 0;1 0 1 0 1 0 0;1 0 0 1 0 0 1];
V=[1 0 0 1 1 0 0];
a=msn_fit(X,zeros(7,1),struct('map','logscale','neighbors',4,'maxIter',1));
msn_predict(a,repmat(V,16,1),memo);
q=memo('query');
[~,order]=sort(sum((a.training-q.Q(1,:)).^2,2));
assert(isequal(q.id,repmat(order(1:4)',16,1)));
msn_predict(a,V,memo);
one=memo('query');
assert(isequal(q.id(1,:),one.id));
end
