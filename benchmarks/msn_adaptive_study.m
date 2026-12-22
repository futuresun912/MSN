function [rows,names,variants]=msn_adaptive_study(seeds,design,file,includeFeature)
%MSN_ADAPTIVE_STUDY Cross the training and prediction extensions.
% Each fit yields raw Weber, pooled, classic and adaptive predictions on
% the same test rows. Validation outcomes are used only for calibration.
if nargin<1, seeds=56001:56050; end
if nargin<2, design='masked'; end
if nargin<3, file=''; end
if nargin<4, includeFeature=false; end
validateattributes(includeFeature,{'numeric','logical'},{'binary','scalar'});
design=validatestring(design,{'masked','noisy','weak','moderate','strong', ...
    'subtle','near','mixed','opposite'});
validateattributes(seeds,{'numeric'},{'vector','integer','nonempty','>=',0,'<',2^32});
assert(numel(unique(seeds))==numel(seeds),'Use distinct seeds.');
if ~isempty(file) && isfile(file), error('MSN:Exists','Choose a new CSV.'); end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
names={'seed','variant','share_tol','contrasts','accepted','objective','unrestricted', ...
    'entry_f1','zero_hits','lost','relative_error','eligible','false_ties','true_ties', ...
    'all_ties','target_ties','weight_classic','weight_adaptive','distance_power','sites', ...
    'raw_rmse','raw_mae','mean_rmse','mean_mae','classic_rmse','classic_mae', ...
    'adaptive_rmse','adaptive_mae','fit_seconds','classic_seconds','adaptive_seconds'};
variants={'shared','adaptive'};
if includeFeature, variants{end+1}='feature'; end
rows=zeros(numel(variants)*numel(seeds),numel(names)); r=0;
shift=0; factor=1;
switch design
    case 'weak', shift=.75;
    case 'moderate', shift=1.5;
    case 'strong', shift=3.5;
    case 'subtle', factor=1.1;
    case 'near', factor=1.25;
    case 'opposite', factor=-1;
    case 'mixed', factor=[1.25;1;1;1.25];
end
for seed=double(reshape(seeds,1,[]))
    [X,y,g,V,v,T,t,truth,E]=msn_draw(seed,shift,factor);
    if strcmp(design,'noisy')
        [a,b]=find(triu(g(:)~=g(:)',1));
        wrong=[a b];
        E=[E;wrong(randperm(size(wrong,1),40),:)];
    end
    for j=1:numel(variants)
        o=struct('k',1,'p',1,'mu',.5,'lambda1',1e-4,'lambda2',1e-3, ...
            'intercept',false,'standardize',false,'start','zero','neighbors',10, ...
            'edges',E,'coarseIter',160,'maxIter',30,'coarseGraph','diffusion', ...
            'coarseSearch',variants{j});
        clock=tic;
        m=msn_fit(X,y,o);
        fitTime=toc(clock);
        clock=tic;
        [classic,s]=msn_calibrate(m,V,v);
        classicTime=toc(clock);
        clock=tic;
        [adaptive,q]=msn_calibrate(m,V,v,'adaptive');
        adaptiveTime=toc(clock);
        assert(isequal(m.Theta,adaptive.Theta) && isequal(m.bias,adaptive.bias));
        assert(sqrt(q.calibratedMSE)+q.calibratedMAE<=sqrt(q.localMSE)+q.localMAE+1e-9);
        center=m; center.calibration=struct('localWeight',0);
        metric=@(model) msn_metrics(t,msn_predict(model,T),'regression');
        [score,ties]=msn_graph_scores(m.Theta,truth,g,E,false);
        assert(score(8)==270 && score(10)==225);
        u=m.info.coarse;
        tol=m.options.shareTol; contrasts=0;
        if isfield(u,'pursuit')
            tol=u.pursuit.shareTol;
            contrasts=u.pursuit.contrasts;
        end
        assert(m.info.objective(end)<=u.unrestrictedObjective);
        r=r+1;
        rows(r,:)=[seed j tol contrasts u.accepted m.info.objective(end) u.unrestrictedObjective ...
            score([6 7 9 5]) ties s.localWeight q.localWeight q.distancePower ...
            strcmp(q.predictor,'sites') metric(m) metric(center) metric(classic) ...
            metric(adaptive) fitTime classicTime adaptiveTime];
    end
end
assert(all(isfinite(rows(:))));
if ~isempty(file)
    fid=fopen(file,'w'); assert(fid>=0,'Cannot create output file.');
    done=onCleanup(@()fclose(fid)); %#ok<NASGU>
    fprintf(fid,'%s\n',strjoin(names,','));
    for j=1:r
        fprintf(fid,'%d,%s',rows(j,1),variants{rows(j,2)});
        fprintf(fid,',%.17g',rows(j,3:end)); fprintf(fid,'\n');
    end
end
end
