function [rows,names,variants]=msn_sparse_study(seeds,design,file)
%MSN_SPARSE_STUDY Penalized structure search and false-sharing controls.
% No fitted model receives truth, group IDs, test data or the true count
% of coefficients. Compare methods within each seed and graph.
if nargin<1, seeds=49001:49030; end
if nargin<2, design='masked'; end
if nargin<3, file=''; end
design=validatestring(design,{'masked','noisy','near','opposite'});
validateattributes(seeds,{'numeric'},{'nonempty','vector','integer','>=',0,'<',2^32});
assert(numel(unique(seeds))==numel(seeds),'Use distinct seeds.');
if ~isempty(file) && isfile(file), error('MSN:Exists','Choose a new output file.'); end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
names={'seed','variant','lambda1','lambda2','row_f1','entry_f1','cluster_f1', ...
    'shared_f1','relative_error','exact_entry_f1','local_zero_hits','local_zero_total', ...
    'deleted_signals','signal_total','exact_shared_f1','weber_rmse','weber_mae', ...
    'objective','unrestricted_objective','accepted','blocks','steps','selected_terms', ...
    'used_joint','eligible_pairs','false_ties','true_ties','all_ties','fit_seconds'};
variants={'v5_path','matched','independent','shared','refit','serial','joint','wide'};
cases=1:5; factor=1;
if strcmp(design,'noisy'), cases=1:7; end
if strcmp(design,'near'), factor=1.25; cases=2:5; end
if strcmp(design,'opposite'), factor=-1; cases=2:5; end
cases=[cases 8];
rows=zeros(numel(seeds)*numel(cases),numel(names)); r=0;
for seed=double(reshape(seeds,1,[]))
    [X,y,g,~,~,T,t,truth,E]=msn_draw(seed,0,factor);
    if strcmp(design,'noisy')
        [a,b]=find(triu(g(:)~=g(:)',1));
        wrong=[a b];
        E=[E;wrong(randperm(size(wrong,1),40),:)];
    end
    for v=cases
        o=struct('k',1,'p',1,'mu',.5,'lambda1',1e-4,'lambda2',1e-3, ...
            'intercept',false,'standardize',false,'start','zero','neighbors',10, ...
            'edges',E,'coarseIter',160,'maxIter',30,'coarseGraph','diffusion');
        switch v
            case 1
                o.accelerate=true; o.lambdaGrid=[.001 .002 .004];
            case 2
                o.accelerate=true;
            case {3,4}
                o.coarseSearch=variants{v};
            case 8
                o.coarseSearch='shared'; o.shareTol=1;
            case 5
                o.coarseGraph='triangles'; o.lambda2=1e-4;
            case {6,7}
                o.lambda1=.001;
                if v==7, o.coarseSearch='joint'; end
        end
        clockFit=tic;
        m=msn_fit(X,y,o);
        if v==5, m=msn_refit(m,y); end
        elapsed=toc(clockFit);
        f=m.info; w=m.Theta;
        score=msn_graph_scores(w,truth,g,E,false);
        if factor~=1
            % With no positive truth, use false ties instead of sharing F1.
            score([4 11])=NaN;
        end
        metrics=msn_metrics(t,msn_predict(m,T),'regression');
        if v==5
            opt=[NaN NaN 0 f.refit.groups 0 f.refit.terms 0];
        else
            c=f.coarse; terms=0; steps=c.iterations;
            if v==1, steps=sum(f.path.coarseSteps); end
            if isfield(c,'pursuit') && c.pursuit.selected>0
                q=c.pursuit;
                terms=q.terms(q.selected);
                assert(abs(c.candidateObjective-q.objective(q.selected))<1e-9);
            end
            assert(f.objective(end)<=c.unrestrictedObjective);
            opt=[f.objective(end) c.unrestrictedObjective c.accepted c.blocks steps terms c.joint];
        end
        r=r+1;
        rows(r,:)=[seed v m.options.lambda1 m.options.lambda2 score metrics opt ...
            ties(w,truth,g,E) elapsed];
    end
end
missing=false(size(rows));
missing(rows(:,2)==5,18:19)=true;
if factor~=1, missing(:,[8 15])=true; end
assert(all(isnan(rows(missing))) && all(isfinite(rows(~missing))));
if ~isempty(file)
    f=fopen(file,'w'); assert(f>=0,'Cannot create output file.');
    closeFile=onCleanup(@()fclose(f)); %#ok<NASGU>
    fprintf(f,'%s\n',strjoin(names,','));
    for j=1:r
        fprintf(f,'%.0f,%s',rows(j,1),variants{rows(j,2)});
        fprintf(f,',%.17g',rows(j,3:end)); fprintf(f,'\n');
    end
end
end

function result=ties(W,T,g,E)
% Comparable coordinates are truly nonzero on both sides of an unseen
% cross-group pair. Exact matches must be between distinct whole models.
g=g(:); E=sort(E,2);
pairs=triu(g~=g',1);
pairs(sub2ind(size(pairs),E(:,1),E(:,2)))=false;
[a,b]=find(pairs);
eligible=T(:,a)~=0 & T(:,b)~=0;
target=eligible & T(:,a)==T(:,b);
tied=W(:,a)~=0 & W(:,a)==W(:,b) & any(W(:,a)~=W(:,b),1);
result=[nnz(eligible) nnz(tied & eligible & ~target) nnz(tied & target) nnz(tied)];
end
