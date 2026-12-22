function rows=msn_calibration_study(folder,file)
%MSN_CALIBRATION_STUDY Compare two calibrations of one compact regression fit.
% Use the existing five splits, or generate another set with prepare_calibration.py.
% Group by subject for Parkinsons and by exact features for Sarcos and Wine.
% The validation rows serve both model selection and calibration. The test
% rows enter neither step. Each CSV row contains one split's aggregates.
if nargin<2, file=''; end
if ~isempty(file) && isfile(file), error('MSN:Exists','Choose a new CSV file.'); end
names={'parkinsons','sarcos','wine','parkinsons','sarcos','wine'};
plans={'split','split','split','grouped','grouped','grouped'};
fields=['seed,config,n_valid,relative_gap,weight_v6,weight_v7,distance_power,' ...
    'local_rmse,local_mae,mean_rmse,mean_mae,v6_rmse,v6_mae,v7_rmse,v7_mae,' ...
    'fit_seconds,cal6_seconds,cal7_seconds,predict6_seconds,predict7_seconds'];
rows=zeros(5*numel(names),20);
format=['%s,%s' repmat(',%.17g',1,size(rows,2)) '\n'];
if ~isempty(file)
    f=fopen(file,'w'); assert(f>=0,'Cannot write benchmark.');
    closeFile=onCleanup(@()fclose(f)); %#ok<NASGU>
    fprintf(f,'plan,dataset,%s\n',fields);
end
r=0;
for j=1:numel(names)
    name=names{j}; plan=plans{j};
    D=load(fullfile(folder,[name '.mat']));
    S=load(fullfile(folder,[plan '_' name '.mat']));
    assert(numel(S.seeds)==5 && numel(unique(S.seeds))==5);
    if strcmp(plan,'grouped')
        if strcmp(name,'parkinsons')
            id=D.subject_id;
        else
            % Identical feature vectors belong to the same partition.
            [~,~,id]=unique(D.X,'rows');
        end
    end
    for c=1:numel(S.seeds)
        tr=S.train(:,c); va=S.valid(:,c); te=S.test(:,c);
        index=[tr;va;te];
        assert(numel(unique(index))==numel(index) && all(index>=1 & index<=size(D.X,1)));
        if strcmp(plan,'grouped')
            assert(isempty(intersect(id(tr),id(va))) && isempty(intersect(id(tr),id(te))) ...
                && isempty(intersect(id(va),id(te))),'Group overlap.');
        end
        V=D.X(va,:); z=D.y(va);
        timer=tic;
        [m,~,which]=msn_select(D.X(tr,:),D.y(tr),V,z,'regression','compact');
        fit=toc(timer); timer=tic;
        [v6,q6]=msn_calibrate(m,V,z);
        cal6=toc(timer); timer=tic;
        [v7,q7]=msn_calibrate(m,V,z,'adaptive');
        cal7=toc(timer);
        assert(sqrt(q7.calibratedMSE)+q7.calibratedMAE<=sqrt(q7.localMSE)+q7.localMAE+1e-9);
        assert(isequal(m.Theta,v7.Theta) && isequal(m.bias,v7.bias));
        weights=[q6.localWeight q7.localWeight];
        assert(all(weights>=0 & weights<=1));
        center=m; center.calibration=struct('localWeight',0);
        % Keep public inference in the evaluation loop for all four predictors.
        T=D.X(te,:); t=D.y(te);
        metrics=@(fit) msn_metrics(t,msn_predict(fit,T),'regression');
        scores=[metrics(m) metrics(center) metrics(v6) metrics(v7)];
        % Warmed-up inference only. Alternate order within each split.
        models={v6,v7}; elapsed=zeros(4,2);
        for repeat=1:4
            for k=1:2
                pick=1+mod(repeat+k,2);
                timer=tic;
                msn_predict(models{pick},T);
                elapsed(repeat,pick)=toc(timer);
            end
        end
        r=r+1;
        rows(r,:)=[S.seeds(c) which numel(va) m.info.relativeGapBound weights q7.distancePower ...
            scores fit cal6 cal7 median(elapsed,1)];
        assert(all(isfinite(rows(r,:))));
        fprintf(['MSN_CALIB,' format],plan,name,rows(r,:));
        if ~isempty(file), fprintf(f,format,plan,name,rows(r,:)); end
    end
end
end
