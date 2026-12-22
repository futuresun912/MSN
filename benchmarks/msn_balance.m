function [rows,names,variants]=msn_balance(seeds,design,file)
%MSN_BALANCE Test graph robustness, sparse fits and held-out prediction.
% All models report ordinary K=10, a mean-coefficient control and an
% optional validation blend on the same independent test observations.
if nargin<1, seeds=41001:41030; end
if nargin<2, design='masked'; end
if nargin<3, file=''; end
design=validatestring(design,{'masked','noisy','separated'});
validateattributes(seeds,{'numeric'},{'nonempty','vector','integer','>=',0,'<',2^32});
assert(numel(unique(seeds))==numel(seeds),'Use distinct seeds.');
if ~isempty(file) && isfile(file), error('MSN:Exists','Choose a new output file.'); end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
names={'seed','variant','lambda','row_f1','entry_f1','cluster_f1','shared_f1', ...
    'relative_error','exact_entry_f1','local_zero_hits','local_zero_total', ...
    'deleted_signals','signal_total','exact_shared_f1','weber_rmse','weber_mae', ...
    'mean_rmse','mean_mae','mixed_rmse','mixed_mae','local_weight','fit_seconds', ...
    'calibration_seconds','objective','unrestricted_objective','accepted', ...
    'blocks','coarse_steps','face_steps','total_coarse_steps','terms','edges'};
variants={'triangles','diffusion','accelerated','path','v4_refit'};
cases=1:4;
if strcmp(design,'noisy')
    % Inter-block links preclude an active-face solve. No duplicate trial.
    cases=[1 2 4];
elseif strcmp(design,'masked')
    cases=1:5;
end
rows=zeros(numel(seeds)*numel(cases),numel(names)); r=0;
for seed=double(reshape(seeds,1,[]))
    shift=3.5*strcmp(design,'separated');
    [X,y,g,V,v,T,t,truth,E]=msn_draw(seed,shift);
    if strcmp(design,'noisy')
        % Corrupt the training graph with false cross-group edges.
        % Remove these pairs from both link and shared-coordinate scoring.
        [a,b]=find(triu(g(:)~=g(:)',1));
        wrong=[a b];
        E=[E;wrong(randperm(size(wrong,1),40),:)];
    end
    for variant=cases
        o=struct('k',1,'p',1,'mu',.5,'lambda1',.001,'lambda2',.001, ...
            'intercept',false,'standardize',false,'start','zero','neighbors',10, ...
            'edges',E,'coarseIter',160,'maxIter',30);
        if ismember(variant,2:4), o.coarseGraph='diffusion'; end
        o.accelerate=ismember(variant,[3 4]);
        if variant==4, o.lambdaGrid=[.001 .002 .004]; end
        if variant==5, o.lambda1=.0001; o.lambda2=.0001; end
        ticFit=tic;
        m=msn_fit(X,y,o);
        if variant==5, m=msn_refit(m,y); end
        fit=toc(ticFit);
        ticCal=tic;
        [mix,q]=msn_calibrate(m,V,v);
        calibration=toc(ticCal);
        assert(q.calibratedMSE<=q.localMSE+1e-10*max(1,q.localMSE));
        assert(q.calibratedMAE<=q.localMAE+1e-10*max(1,q.localMAE));
        avg=mix; avg.calibration.localWeight=0;
        % No fitted hyperparameters or validation weights change below.
        raw=msn_predict(m,T);
        center=msn_predict(avg,T);
        adj=msn_predict(mix,T);
        assert(norm(adj-(q.localWeight*raw+(1-q.localWeight)*center),Inf)<1e-9);
        metrics=[msn_metrics(t,raw,'regression') msn_metrics(t,center,'regression') ...
            msn_metrics(t,adj,'regression')];
        structure=msn_graph_scores(m.Theta,truth,g,E,false);
        if variant==5
            diagnostics=[NaN NaN 0 m.info.refit.groups 0 0 0 m.info.refit.terms];
        else
            c=m.info.coarse;
            steps=c.iterations; terms=0;
            if variant==4
                a=m.info.path;
                steps=sum(a.coarseSteps);
                terms=a.terms(a.selected);
            end
            value=m.info.objective(end);
            assert(value<=c.unrestrictedObjective);
            diagnostics=[value c.unrestrictedObjective c.accepted c.blocks ...
                c.iterations c.faceSteps steps terms];
        end
        r=r+1;
        rows(r,:)=[seed variant m.options.lambda1 structure metrics q.localWeight ...
            fit calibration diagnostics size(E,1)];
    end
end
missing=false(size(rows));
missing(rows(:,2)==5,24:25)=true;
assert(all(isnan(rows(missing))) && all(isfinite(rows(~missing))));
if ~isempty(file)
    f=fopen(file,'w'); assert(f>=0,'Cannot create output file.');
    closeFile=onCleanup(@()fclose(f)); %#ok<NASGU>
    fprintf(f,'%s\n',strjoin(names,','));
    for i=1:r
        fprintf(f,'%.0f,%s',rows(i,1),variants{rows(i,2)});
        fprintf(f,',%.17g',rows(i,3:end)); fprintf(f,'\n');
    end
end
end
