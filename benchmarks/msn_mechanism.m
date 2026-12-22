function rows=msn_mechanism(seeds,file)
%MSN_MECHANISM Controlled recovery from zero on one connected training graph.
% This is a mechanism check with an orthogonal design, separate from Fig. 3.
% No screening, group initializer, validation search, anchor or prediction.
if nargin<1, seeds=21001:21020; end
if nargin<2, file=''; end
validateattributes(seeds,{'numeric'},{'nonempty','vector','integer','>=',0,'<',2^32});
assert(numel(unique(seeds))==numel(seeds));
state=rng; cleanup=onCleanup(@()rng(state)); %#ok<NASGU>
if ~isempty(file)
    if isfile(file), error('MSN:Exists','Choose a new output file.'); end
    f=fopen(file,'w'); assert(f>=0);
    closeFile=onCleanup(@()fclose(f)); %#ok<NASGU>
    fprintf(f,['seed,variant,row_f1,entry_f1,cluster_f1,shared_f1,relative_error,' ...
        'zero_rows,zeros_in_active,objective0,objective\n']);
end
% All rows have nonzero observations on all four coordinates.
X=repmat([1 1 1 1;1 -1 1 -1;1 1 -1 -1;1 -1 -1 1],4,1);
g=[ones(1,8),2*ones(1,8)];
[i,j]=find(triu(g==g',1));
edges=[i j;1 9];
[a,b]=find(triu(true(16),1));
same=g(a)==g(b);
u=a(~same); v=b(~same);
rows=zeros(numel(seeds)*5,10);
r=0;
for seed=reshape(seeds,1,[])
    rng(double(seed),'twister');
    z=1.5+rand(3,1);
    W=[z(1) z(1);z(2) -z(2);0 z(3);0 0];
    T=W(:,g);
    y=sum(X.*T',2)+.1*randn(16,1);
    perm=randperm(16);
    for mode={'joint','rows','edges','rewired','msn22'}
        o=struct('intercept',false,'standardize',false,'start','zero', ...
            'k',1,'p',1,'tol',0,'maxIter',500,'mu',.5,'lambda1',.001, ...
            'lambda2',.001,'edges',edges,'epsilon',1e-4);
        switch mode{1}
            case 'rows', o.mu=0;
            case 'edges', o.mu=1;
            case 'rewired', o.edges=perm(edges);
            case 'msn22', o.k=2; o.p=2;
        end
        m=msn_fit(X,y,o);
        A=m.Theta;
        s=msn_structure(m);
        fused=sqrt(sum((A(:,a)-A(:,b)).^2,1))<=.05;
        shared=abs(A(:,u))>.05 & abs(A(:,v))>.05 & abs(A(:,u)-A(:,v))<=.05;
        isShared=T(:,u)~=0 & T(:,u)==T(:,v);
        vals=[f1(s.active,any(T,2)),f1(A~=0,T~=0),f1(fused,same),...
            f1(shared,isShared),norm(A-T,'fro')/norm(T,'fro'),s.zeroRows, ...
            s.zeroEntriesInActive,m.info.objective([1 end])'];
        assert(all(isfinite(vals)));
        r=r+1; rows(r,:)=[seed vals];
        if ~isempty(file)
            fprintf(f,'%d,%s',seed,mode{1});
            fprintf(f,',%.17g',vals); fprintf(f,'\n');
        end
    end
end
end

function v=f1(pred,target)
v=2*nnz(pred(:)&target(:))/max(1,nnz(pred)+nnz(target));
end
