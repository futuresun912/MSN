function rows=benchmark_msn(dataDir,name,plan,columns)
%BENCHMARK_MSN Run MSN22 on one prepared dataset. The last two scores
% describe the same warm start before any optimization, for diagnosis only.
if nargin<3, plan='split'; end
if nargin<4, columns=1:5; end
plan=validatestring(plan,{'split','grouped'});
tasks={'colon','relathe','pcmac','basehock','parkinsons','sarcos','wine'};
name=validatestring(name,tasks);
if strcmp(name,'colon'), family='small';
elseif any(strcmp(name,tasks(2:4))), family='text';
else, family='regression';
end
grid=msn_grid(family);
D=load(fullfile(dataDir,[name '.mat']),'X','y');
S=load(fullfile(dataDir,[plan '_' name '.mat']));
validateattributes(columns,{'numeric'},{'integer','vector','positive','<=',5});
if numel(unique(columns))~=numel(columns), error('MSN:Split','Repeated split.'); end
rows=zeros(numel(columns),18);
for j=1:numel(columns)
    c=columns(j);
    tr=S.train(:,c); va=S.valid(:,c); te=S.test(:,c);
    allRows=[tr;va;te];
    assert(numel(unique(allRows))==numel(allRows) && all(allRows>=1 & allRows<=size(D.X,1)));
    % Only the disjoint training and validation subsets enter selection.
    ticID=tic;
    [m,init,best,fitTime]=select_model(D.X(tr,:),D.y(tr),D.X(va,:),D.y(va),grid);
    searchTime=toc(ticID);
    ticID=tic;
    [~,score]=msn_predict(m,D.X(te,:));
    predictTime=toc(ticID);
    metrics=msn_metrics(D.y(te),score,m.options.task);
    [~,base]=msn_predict(init,D.X(te,:));
    control=msn_metrics(D.y(te),base,m.options.task);
    [fraction,near,entry,pairs]=structure(m);
    a=m.info;
    rows(j,:)=[S.seeds(c),best,metrics,fitTime,predictTime,searchTime, ...
        a.iterations,a.converged,a.objective(1),a.objective(end), ...
        numel(m.transform.columns),fraction,near,entry,pairs,control];
    assert(all(isfinite(rows(j,:))));
    fprintf('MSN_ROW,%s,%s',plan,name);
    fprintf(',%.17g',rows(j,:));
    fprintf('\n');
end
end

function [model,init,which,seconds]=select_model(X,y,V,z,grid)
best=Inf;
for i=1:numel(grid)
    t=tic;
    [candidate,warm]=msn_fit(X,y,grid{i});
    elapsed=toc(t);
    if isempty(z)
        assert(numel(grid)==1); cost=0;
    else
        [~,s]=msn_predict(candidate,V);
        measures=msn_metrics(z,s,candidate.options.task);
        if strcmp(candidate.options.task,'classification')
            cost=-mean(measures);
        else
            cost=mean(measures);
        end
    end
    if cost<best
        init=warm; model=candidate; best=cost; which=i; seconds=elapsed;
    end
end
end

function [fraction,near,entry,pairs]=structure(m)
% Report support over input features and the release's relative diagnostic
% including bias. Pairwise calculation includes the diagonal and all orders.
fraction=mean(any(m.Theta~=0,2));
T=[m.Theta;m.bias'];
r=sqrt(sum(T.^2,2));
near=mean(r<=.1*mean(r));
entry=mean(abs(T(:))<=.1*mean(abs(T(:))));
T=T(any(T,2),:);
q=sum(T.^2,1);
dist=sqrt(max(0,q'+q-2*(T'*T)));
dist(1:size(T,2)+1:end)=0;
pairs=mean(dist(:)<=.1*mean(dist(:)));
end
