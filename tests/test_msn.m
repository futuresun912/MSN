function test_msn()
%TEST_MSN Run from the project root with addpath('tests'); test_msn
test_msn_oracle();
test_msn_predict();
test_msn_blocks();
test_msn_anchor();
test_msn_structure();
test_msn_coarse();
test_msn_diffuse();
test_msn_face();
test_msn_fused();
test_msn_balance();
test_msn_consensus();
test_msn_cut();
test_msn_pursuit();
test_adaptive_sharing();
test_msn_adaptive();
test_msn_distances();
test_msn_calibration_batch();
test_budget_oracle();
test_msn_local();
test_msn_feature();
test_msn_refit();
test_msn_divide();
assert(isequal(msn_metrics([0 1 0 1],[-1 0 0 1],'classification'),[.75 .875]));
assert(isequal(msn_metrics([1 -1],[0 0],'regression'),[1 1]));
bad(@()msn_metrics([0 0],[0 1],'classification'),'MSN:AUC');
X=[(-3:3)',[0;0;1;1;1;0;0],ones(7,1)];
y=2*X(:,1)+3;
for k=1:2
    for p=1:2
        o=struct('p',p,'k',k,'neighbors',2,'maxIter',40,'tol',0);
        m=msn_fit(X,y,o);
        assert(all(isfinite(m.info.objective)) && m.info.iterations==40);
        assert(~m.info.converged && m.info.edgeMultiplicity==14);
        assert(abs(m.info.power-k*p/(k+p))<1e-12);
        assert(all(m.Theta(3,:)==0));
        [~,s,W]=msn_predict(m,X);
        assert(max(abs(s-sum([m.training ones(7,1)].*W',2)))<1e-11);
    end
end
% The bias is exempt from the row penalty. One row has no automatic edges.
m=msn_fit([1 2],7);
assert(msn_predict(m,[10 8])==7 && m.info.edgeCount==0);
m=msn_fit(X,y,struct('lambda1',100,'lambda2',100,'mu',0));
assert(nnz(m.Theta)==0 && max(abs(msn_predict(m,X)-3))<1e-11);
% A coincident site can be the geometric median, or require a correction.
m=msn_fit(ones(5,1),ones(5,1));
m.bias=[2;2;2;-3;7];
assert(abs(msn_predict(m,1)-2)<1e-10);
m.bias=[0;1;1;1;-3];
assert(abs(msn_predict(m,1)-1)<1e-4);
% Check batched inference against a one-row call, including the last block.
o=struct('start','local','neighbors',5,'maxIter',10);
m=msn_fit(X,y,o);
Q=X(mod(0:256,7)+1,:);
s=msn_predict(m,Q);
for j=[1 17 256 257]
    assert(abs(msn_predict(m,Q(j,:))-s(j))<1e-9);
end
m=msn_fit(X,y,struct('start','tangent','map','logscale'));
assert(all(isfinite(msn_predict(m,X))));
c=struct('task','classification','map','tfidf','maxFeatures',2,'maxIter',20);
t=[-3;-3;-3;8;8;8;8];
m=msn_fit(sparse(X+3),t,c);
assert(numel(m.transform.columns)==2 && nnz(any(m.Theta,2))<=2);
[pred,score]=msn_predict(m,sparse(X+3));
assert(isequal(pred,11*(score>=0)-3));
bad(@()msn_fit(X,t,c),'MSN:Counts');
bad(@()msn_fit(X,y,struct('unknown',1)),'MSN:Option');
bad(@()msn_fit(X,y,struct('anchor',.2,'k',1)),'MSN:Anchor');
bad(@()msn_fit(X,y,struct('fixedAlpha','both','anchor',.1)),'MSN:FixedAlpha');
bad(@()msn_fit(X,y,struct('fixedAlpha','edges','p',1)),'MSN:FixedAlpha');
bad(@()msn_fit(X,y,struct('support',[2 2])),'MSN:Support');
bad(@()msn_fit(X,y,struct('edges',[1 1])),'MSN:Edges');
bad(@()msn_fit(X,ones(7,1),c),'MSN:Classes');
bad(@()msn_predict(m,ones(5,4)),'MSN:Width');
% Graph components, including isolated vertices.
[m,b]=msn_fit(X,y,struct('edges',[1 2;2 3],'start','components'));
assert(isequal(b.bias(4:end),y(4:end)) && m.info.edgeCount==2);
o=struct('partitions',3);
m=msn_fit(ones(7,2),y,o);
assert(numel(unique(m.info.partition))==3 && all(isfinite(msn_predict(m,ones(3,2)))));
bad(@()msn_fit(X,y,struct('partitions',2,'edges',[1 2])),'MSN:Partition');
% Compatibility interface and isolation of held-out values from training.
d=struct('X_train',X,'X_val',X(1:4,:));
r=struct('y_train',t,'y_val',t(1:4));
hp=struct('cla_flag',true,'num_K',2,'num_cluster',2,'outer_iter_max',15);
[W,a]=MSN_Lasso(d,r,hp);
assert(isequal(size(W),[3 7]) && isfinite(a.auc));
d.X_val(:,1)=1000;
r.y_val(:)=8;
[V,a]=MSN_Lasso(d,r,hp);
assert(isequal(V,W) && isnan(a.auc));
[g,B,m]=MSN_Lasso_boost(d,r,hp);
assert(isequal(size(B),size(W)) && isequal(size(g),[3 1]));
assert(all(isfinite(msn_predict(m,X(:,1:2)))));
fprintf('MSN tests passed.\n');
end
function bad(f,id)
try
    f();
catch err
    assert(strcmp(err.identifier,id),err.message);
    return
end
error('Expected an error with ID %s',id);
end

function test_msn_blocks()
%TEST_MSN_BLOCKS A single edge in the last block still participates in fusion.
% For the 257 disjoint pairs, symmetry reduces the MSN22 objective to
% 0.5*(u-1)^2 + 0.001*(sqrt(n)+n)*abs(u) with one nonzero feature.
n=514;
X=zeros(n,1024);
X(:,1)=1;
y=repmat([1;-1],n/2,1);
o=struct('intercept',false,'standardize',false,'start','zero', ...
    'edges',reshape(1:n,2,[])','lambda1',.001,'lambda2',.001,'mu',.5,'maxIter',7);
m=msn_fit(X,y,o);
expected=1-.001*(sqrt(n)+n);
assert(norm(m.Theta(1,:)-expected*y',Inf)<1e-12);
assert(nnz(m.Theta)==n && m.info.edgeCount==n/2);
assert(max(abs(m.info.edgeNorms-2*expected))<1e-12);
% The anchored optimum shrinks by 1+eta*n for this fixture.
o.anchor=.1; o.accelerate=true; o.maxIter=23; o.tol=0;
m=msn_fit(X,y,o);
assert(norm(m.Theta(1,:)-(expected/1.1)*y',Inf)<1e-10);
assert(m.info.gapBound<1e-10);
end
