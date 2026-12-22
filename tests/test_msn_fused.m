function test_msn_fused()
% A model with repeated coefficients, a bias, sparse storage and a
% nonzero global correction. Repeat queries across the 256-row boundary.
X=[(1:60)',sin((1:60)')];
m=msn_fit(X,X(:,1),struct('maxIter',2,'standardize',false,'neighbors',10));
U=[-2 1 2 1;1 3 -2 1;2 -5 4 1];
index=[ones(1,9),2*ones(1,6),repmat([1 2 3 4 2],1,9)];
m.Theta=sparse(U(1:2,index));
m.bias=reshape(U(3,index),[],1);
m.globalW=[.1;-.1;2];
B=[0;7;8;11;16;21;23;26;47;53;60];
Q=repmat([B cos(B)],27,1);
for k=[6 10 36 60 70]
    m.options.neighbors=k;
    [p,s,L]=msn_predict(m,Q);
    assert(isequal(p,s));
    for r=1:numel(B)
        % One query bypasses the count-based path. The all-row case
        % is also checked by a separate midpoint example below.
        [~,one,V]=msn_predict(m,Q(r,:));
        rows=r:numel(B):size(Q,1);
        assert(max(abs(s(rows)-one))<1e-7);
        assert(max(max(abs(L(:,rows)-V)))<1e-8);
    end
    assert(max(abs(s-sum([Q ones(size(Q,1),1)].*(L+m.globalW)',2)))<1e-10);
end
% The first neighborhood has four exact copies of its median and two
% opposite sites. The other sites in the model have zero local weight.
m.options.neighbors=6;
m.Theta(:)=0;
m.bias=[1;1;1;1;0;2;1e10*ones(54,1)];
m.globalW(:)=0;
[~,s,L]=msn_predict(m,zeros(9,2));
assert(all(s==1) && all(L(3,:)==1));
% Multiplicities must not be discarded. The first six include four 0s.
m.bias(1:6)=[0;0;0;0;3;3];
m.options.weberTol=1e-10;
[~,s]=msn_predict(m,zeros(9,2));
assert(max(abs(s))<1e-8);
m.options.neighbors=60;
m.bias=[-ones(30,1);3*ones(30,1)];
[p,s,L]=msn_predict(m,Q);
assert(all(p==1) && all(s==1) && all(L(3,:)==1));
assert(isempty(msn_predict(m,zeros(0,2))));
end
