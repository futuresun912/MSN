function msn_path(dataDir,name,file)
%MSN_PATH Full-width MSN22 regularization sweep on the first training split.
% No screening, anchor, support refit or model selection. Includes Fig. 11's
% convergence setting. Report exact feature zeros separately from near ties.
name=validatestring(name,{'colon','wine','sarcos','parkinsons'});
D=load(fullfile(dataDir,[name '.mat']),'X','y');
S=load(fullfile(dataDir,['split_' name '.mat']));
tr=S.train(:,1); te=S.test(:,1);
assert(isempty(intersect(tr,te)));
if isfile(file), error('MSN:Exists','Choose a new output file.'); end
f=fopen(file,'w'); assert(f>=0);
cleanup=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,['dataset,seed,lambda,mu,score1,score2,width,zero_rows,zeros_in_active,' ...
    'edges,fused,near_edges,near_entries_in_active,steps,stable,objective0,objective10,objective\n']);
o=struct('maxIter',500,'tol',1e-4,'task','regression');
if strcmp(name,'colon'), o.task='classification'; end
[l,u]=ndgrid(10.^(-4:2),[.2 .4 .6 .8]);
settings=[l(:) u(:);.01 .5];
for j=1:size(settings,1)
    o.lambda1=settings(j,1); o.lambda2=o.lambda1; o.mu=settings(j,2);
    m=msn_fit(D.X(tr,:),D.y(tr),o);
    s=msn_structure(m);
    assert(s.excluded==0);
    [~,score]=msn_predict(m,D.X(te,:));
    quality=msn_metrics(D.y(te),score,o.task);
    a=m.info;
    A=abs(m.Theta(s.active,:));
    near=nnz(A<=.1*mean(A(:)));
    vals=[S.seeds(1),settings(j,:),quality,size(D.X,2),s.zeroRows,s.zeroEntriesInActive,...
          a.edgeCount,nnz(s.fused),nnz(a.edgeNorms<=.1*mean(a.edgeNorms)),near,...
          a.iterations,a.converged,a.objective([1 min(11,end) end])'];
    assert(all(isfinite(vals)));
    fprintf(f,'%s',name); fprintf(f,',%.17g',vals); fprintf(f,'\n');
end
end
