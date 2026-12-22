function rows=msn_local_study(folder,file,names,plans)
%MSN_LOCAL_STUDY Compare fixed and validation-selected support budgets.
% Methods 1,2,3 are the unbudgeted compact baseline and the 75%, 60%
% caps. Method 4 copies the validation winner. Methods 5,6 run the
% unanchored MSN11 and MSN21 controls without a local support constraint.
if nargin<2, file=''; end
if nargin<3, names={'parkinsons','sarcos','wine'}; end
if nargin<4, plans={'split','grouped'}; end
if ~isempty(file) && isfile(file), error('MSN:Exists','Choose a new file.'); end
fields={'seed','method','config','chosen','width','retained','budget','active', ...
    'local_zeros','train_entries','test_zeros','test_entries','train_max','test_max', ...
    'patterns','valid_rmse','valid_mae','raw_rmse','raw_mae','rmse','mae','weight', ...
    'steps','stopped','relative_gap','search_seconds','extra_seconds','predict_seconds'};
cols=numel(fields);
rows=zeros(numel(plans)*numel(names)*5*6,cols);
fmt=['%s,%s' repmat(',%.15g',1,cols) '\n'];
if ~isempty(file)
    f=fopen(file,'w'); assert(f>=0,'Cannot create output file.');
    closeFile=onCleanup(@()fclose(f)); %#ok<NASGU>
    fprintf(f,'plan,dataset,%s\n',strjoin(fields,','));
end
r=0;
for j=1:numel(names)
    name=validatestring(names{j},{'parkinsons','sarcos','wine'});
    D=load(fullfile(folder,[name '.mat']));
    if strcmp(name,'parkinsons')
        id=D.subject_id;
    else
        [~,~,id]=unique(D.X,'rows');
    end
    for p=1:numel(plans)
        plan=validatestring(plans{p},{'split','grouped'});
        S=load(fullfile(folder,[plan '_' name '.mat']));
        assert(numel(S.seeds)==5 && numel(unique(S.seeds))==5);
        for c=1:5
            tr=S.train(:,c); va=S.valid(:,c); te=S.test(:,c);
            ix=[tr;va;te];
            assert(numel(unique(ix))==numel(ix) && all(ix>=1 & ix<=size(D.X,1)));
            if strcmp(plan,'grouped')
                assert(isempty(intersect(id(tr),id(va))) && isempty(intersect(id(tr),id(te))) ...
                    && isempty(intersect(id(va),id(te))),'Group overlap.');
            end
            X=D.X(tr,:); y=D.y(tr); V=D.X(va,:); z=D.y(va);
            [winner,sel,models]=msn_local_select(X,y,V,z);
            assert(numel(models)==3,'This benchmark requires three distinct budgets.');
            d=sel.budgets(1);
            times=sel.candidateSeconds;
            models{4}=winner; times(4)=sum(times);
            for k=1:2
                timer=tic;
                o=models{1}.options;
                o.k=k; o.p=1; o.anchor=0; o.mu=.1; o.maxIter=60; o.tol=1e-5;
                o.lambda1=.001; o.lambda2=.001;
                m=msn_fit(X,y,o);
                models{4+k}=msn_calibrate(m,V,z,'adaptive');
                times(4+k)=toc(timer);
            end
            % All model choices are now frozen. Do not select by test error.
            T=D.X(te,:); t=D.y(te);
            for k=1:6
                m=models{k}; q=m.calibration; info=m.info;
                s=msn_structure(m);
                uncalibrated=rmfield(m,'calibration');
                raw=msn_metrics(t,msn_predict(uncalibrated,T),'regression');
                [pred,~,local]=msn_predict(m,T);
                timer=tic;
                yhat=msn_predict(m,T);
                seconds=toc(timer);
                assert(norm(yhat-pred,Inf)<1e-8);
                test=msn_metrics(t,pred,'regression');
                active=s.active(m.transform.columns);
                slopes=local(1:end-1,:);
                entries=nnz(active)*numel(te);
                trainMax=max(s.nonzeroBySample);
                testMax=max(sum(slopes~=0,1));
                budget=min(d,m.options.localBudget);
                if k<=4
                    assert(trainMax<=budget && testMax<=budget);
                    assert(~info.converged || info.relativeGapBound<=m.options.gapTol);
                end
                patterns=size(unique(m.Theta(m.transform.columns,:)'~=0,'rows'),1);
                r=r+1;
                rows(r,:)=[S.seeds(c) k sel.config sel.selected size(X,2) d budget nnz(active) ...
                    s.zeroEntriesInActive nnz(active)*numel(tr) entries-nnz(slopes(active,:)) ...
                    entries trainMax testMax patterns sqrt(q.calibratedMSE) q.calibratedMAE ...
                    raw test q.localWeight info.iterations info.converged info.relativeGapBound ...
                    sel.searchSeconds times(k) seconds];
                missing=false(1,cols); missing(25)=k>4;
                assert(all(isfinite(rows(r,~missing))) && all(isnan(rows(r,missing))));
                fprintf(['MSN_LOCAL,' fmt],plan,name,rows(r,:));
                if ~isempty(file), fprintf(f,fmt,plan,name,rows(r,:)); end
            end
        end
    end
end
end
