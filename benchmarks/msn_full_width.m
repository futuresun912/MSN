function rows=msn_full_width(folder,file)
%MSN_FULL_WIDTH Paired Colon control with 2,000 inputs, no screening or anchor.
% Compare the same MSN22 objective before and after enabling consensus.
if nargin<2, file=''; end
if ~isempty(file) && isfile(file), error('MSN:Exists','Choose a new CSV file.'); end
D=load(fullfile(folder,'colon.mat'),'X','y');
S=load(fullfile(folder,'split_colon.mat'),'train','test','seeds');
o=struct('task','classification','lambda1',.01,'lambda2',.01,'mu',.8);
rows=zeros(2*numel(S.seeds),15);
for c=1:numel(S.seeds)
    tr=S.train(:,c); te=S.test(:,c);
    assert(isempty(intersect(tr,te)) && numel(unique([tr;te]))==size(D.X,1));
    for flag=mod(c+(0:1),2)
        o.consensus=logical(flag);
        clockFit=tic;
        m=msn_fit(D.X(tr,:),D.y(tr),o);
        seconds=toc(clockFit);
        a=m.info;
        s=msn_structure(m);
        assert(s.excluded==0 && size(m.Theta,1)==size(D.X,2));
        [~,score]=msn_predict(m,D.X(te,:));
        metrics=msn_metrics(D.y(te),score,o.task);
        accepted=false; steps=0; flows=0;
        if flag
            q=a.consensus;
            accepted=q.accepted; steps=q.newtonSteps; flows=q.flowSteps;
            if accepted
                assert(all(s.fused) && a.relativeGapBound<=1e-6);
                assert(abs(q.dualValue+a.gapBound-a.objective(end))<1e-9);
            end
        end
        rows(2*c-1+flag,:)=[S.seeds(c) flag metrics size(D.X,2) nnz(s.active) ...
            nnz(s.fused) a.edgeCount a.objective(end) accepted ...
            a.relativeGapBound steps flows a.iterations seconds];
    end
end
if ~isempty(file)
    f=fopen(file,'w'); assert(f>=0,'Cannot write benchmark.');
    closeFile=onCleanup(@()fclose(f)); %#ok<NASGU>
    fprintf(f,['seed,enabled,acc,auc,width,active,fused,edges,objective,certified,' ...
        'relative_gap,newton_steps,flow_steps,outer_iterations,fit_seconds\n']);
    fprintf(f,['%.17g' repmat(',%.17g',1,size(rows,2)-1) '\n'],rows');
end
end
