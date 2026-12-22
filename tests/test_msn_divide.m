function test_msn_divide()
% A partitioned model should match independent fits plus one global ridge.
% With an open MATLAB pool this also compares worker and serial solutions.
X=reshape(sin((1:450)*.123)+cos((1:450)*.71),90,5);
y=.5+X(:,1)-.25*X(:,3)+X(:,4).*X(:,5);
for intercept=[true false]
    o=struct('standardize',false,'intercept',intercept,'partitions',4, ...
        'maxIter',12,'tol',0,'ridge',.7);
    m=msn_fit(X,y,o);
    group=m.info.partition;
    assert(isequal(unique(group),(1:4)'));
    assert(m.info.workerLimit>=0 && m.info.workerLimit<=4);
    for j=1:4
        rows=find(group==j);
        part=msn_fit(X(rows,:),y(rows),rmfield(o,'partitions'));
        assert(norm(m.Theta(:,rows)-part.Theta,'fro')<1e-10);
        assert(norm(m.bias(rows)-part.bias)<1e-10);
    end
    residual=y-sum(X.*m.Theta',2)-m.bias;
    Z=X; penalty=o.ridge*eye(size(X,2));
    if intercept
        Z=[Z,ones(size(X,1),1)]; penalty(end+1,end+1)=0;
    end
    expected=(Z'*Z+penalty)\(Z'*residual);
    assert(norm(m.globalW-expected)<1e-10);
    [~,s,W]=msn_predict(m,X);
    assert(norm(s-sum(Z.*W',2)-Z*expected)<1e-9);
end
end
