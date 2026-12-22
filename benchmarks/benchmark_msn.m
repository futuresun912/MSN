function [rows,bounds,blend]=benchmark_msn(dataDir,name,plan,columns,profile)
%BENCHMARK_MSN Run MSN22 on one prepared dataset. The last two scores
% describe the same warm start before any optimization, for diagnosis only.
if nargin<5, profile='classic'; end
profile=validatestring(profile,{'classic','anchored','compact'});
if nargin<3, plan='split'; end
if nargin<4, columns=1:5; end
plan=validatestring(plan,{'split','grouped'});
tasks={'colon','relathe','pcmac','basehock','parkinsons','sarcos','wine'};
name=validatestring(name,tasks);
if strcmp(name,'colon'), family='small';
elseif any(strcmp(name,tasks(2:4))), family='text';
else, family='regression';
end

D=load(fullfile(dataDir,[name '.mat']),'X','y');
S=load(fullfile(dataDir,[plan '_' name '.mat']));
validateattributes(columns,{'numeric'},{'integer','vector','positive','<=',5});
if numel(unique(columns))~=numel(columns), error('MSN:Split','Repeated split.'); end
rows=zeros(numel(columns),18);
bounds=NaN(numel(columns),4);
blend=[];
calibrate=nargout>=3 && strcmp(profile,'compact') && strcmp(family,'regression');
if calibrate, blend=zeros(numel(columns),8); end
for j=1:numel(columns)
    c=columns(j);
    tr=S.train(:,c); va=S.valid(:,c); te=S.test(:,c);
    allRows=[tr;va;te];
    assert(numel(unique(allRows))==numel(allRows) && all(allRows>=1 & allRows<=size(D.X,1)));
    % Only the disjoint training and validation subsets enter selection.
    ticID=tic;
    [m,init,best,fitTime]=msn_select(D.X(tr,:),D.y(tr),D.X(va,:),D.y(va),family,profile);
    searchTime=toc(ticID);
    if calibrate
        % Reuse the validation split for calibration only. Test data have
        % not been scored. Keep the original compact timing and metrics.
        [adjusted,q]=msn_calibrate(m,D.X(va,:),D.y(va));
        pooled=adjusted; pooled.calibration.localWeight=0;
    end
    ticID=tic;
    [~,score]=msn_predict(m,D.X(te,:));
    predictTime=toc(ticID);
    metrics=msn_metrics(D.y(te),score,m.options.task);
    if calibrate
        adjustedScores=msn_metrics(D.y(te),msn_predict(adjusted,D.X(te,:)),m.options.task);
        pooledScores=msn_metrics(D.y(te),msn_predict(pooled,D.X(te,:)),m.options.task);
        blend(j,:)=[S.seeds(c) q.localWeight metrics pooledScores adjustedScores];
        assert(all(isfinite(blend(j,:))));
        fprintf('MSN_MIX,%s,%s',plan,name); fprintf(',%.17g',blend(j,:)); fprintf('\n');
    end
    [~,base]=msn_predict(init,D.X(te,:));
    control=msn_metrics(D.y(te),base,m.options.task);
    [fraction,near,entry,pairs]=structure(m);
    a=m.info;
    rows(j,:)=[S.seeds(c),best,metrics,fitTime,predictTime,searchTime, ...
        a.iterations,a.converged,a.objective(1),a.objective(end), ...
        numel(m.transform.columns),fraction,near,entry,pairs,control];
    assert(all(isfinite(rows(j,:))));
    if ~strcmp(profile,'classic')
        bounds(j,:)=[a.anchorWeight a.gapBound a.relativeGapBound a.objectiveStable];
        assert(all(isfinite(bounds(j,:))) && (~a.converged || a.relativeGapBound<=m.options.gapTol));
        fprintf('MSN_BOUND,%s,%s,%.0f',plan,name,S.seeds(c));
        fprintf(',%.17g',bounds(j,:));
        fprintf('\n');
    end
    fprintf('MSN_ROW,%s,%s',plan,name);
    fprintf(',%.17g',rows(j,:));
    fprintf('\n');
end
end

function [fraction,near,entry,pairs]=structure(m)
% Report support over input features and the release's relative diagnostic
% including bias. Pairwise calculation includes the diagonal and all orders.
fraction=mean(any(m.Theta~=0,2));
% Reduce in the selected space while accounting for excluded zero rows.
denom=size(m.Theta,1)+1;
T=[full(m.Theta(m.transform.columns,:));m.bias'];
r=sqrt(sum(T.^2,2));
near=1-nnz(r>.1*sum(r)/denom)/denom;
entries=denom*size(T,2);
entry=1-nnz(abs(T)>.1*sum(abs(T(:)))/entries)/entries;
T=T(any(T,2),:);
q=sum(T.^2,1);
dist=sqrt(max(0,q'+q-2*(T'*T)));
dist(1:size(T,2)+1:end)=0;
pairs=mean(dist(:)<=.1*mean(dist(:)));
end
