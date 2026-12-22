function [rows,names,variants]=msn_graph_recovery(seeds,design,file)
%MSN_GRAPH_RECOVERY Matched zero-start, graph and post-selection controls.
% Pass 'masked' for the reconstructed study, 'bridged' for a connected
% perturbation or 'orthogonal' for the separate small mechanism check.
if nargin<1, seeds=34001:34030; end
if nargin<2, design='masked'; end
if nargin<3, file=''; end
validateattributes(seeds,{'numeric'},{'nonempty','vector','integer','>=',0,'<',2^32});
assert(numel(unique(seeds))==numel(seeds),'Use distinct seeds.');
design=validatestring(design,{'masked','bridged','orthogonal'});
state=rng; reset=onCleanup(@()rng(state)); %#ok<NASGU>
if ~isempty(file) && isfile(file), error('MSN:Exists','Choose a new output file.'); end
names={'seed','variant','lambda','row_f1','entry_f1','cluster_f1','shared_f1', ...
    'relative_error','exact_entry_f1','local_zero_hits','local_zero_total', ...
    'deleted_signals','signal_total','exact_shared_f1','test_rmse','test_mae', ...
    'objective','unrestricted_objective','accepted','blocks','steps','coarse_steps', ...
    'fit_seconds','refit_seconds','terms','merges'};
variants={'zero','coarse','no_merge','refit','graph_only','ridge','ridge_coarse', ...
    'pooled','zero_stronger','coarse_stronger','matched'};
orthogonal=strcmp(design,'orthogonal');
cases=1:11;
if orthogonal, cases=[1:5 9 10 11]; end
if strcmp(design,'bridged'), cases=[1:5 11]; end
rows=zeros(numel(seeds)*numel(cases),numel(names)); r=0;
for seed=double(reshape(seeds,1,[]))
    if orthogonal
        [X,y,g,T,E]=fixture(seed);
        base=.001; stronger=.03; offset=1e-4; tolerance=0;
    else
        [X,y,g,~,~,test,target,T,E]=msn_draw(seed);
        base=.0001; stronger=.001; offset=1e-6; tolerance=1e-4;
        if strcmp(design,'bridged'), E=connect(E,size(X,1)); end
    end
    for variant=cases
        lambda=base;
        if ismember(variant,[9 10]), lambda=stronger; end
        o=struct('start','zero','intercept',false,'standardize',false,'k',1,'p',1, ...
            'mu',.5,'lambda1',lambda,'lambda2',lambda,'tol',tolerance,'epsilon',offset, ...
            'edges',E,'maxIter',500,'coarseIter',0);
        if ismember(variant,[6 7]), o.start='ridge'; end
        if variant==8, o.start='pooled'; end
        if ismember(variant,[2 7 10])
            o.coarseIter=160;
            o.maxIter=30;
        end
        if variant==11, o.coarseIter=160; end
        refitTime=0; terms=0; merges=0;
        if ismember(variant,3:5)
            % Reuse exactly the same zero-start model. The graph-only
            % control ignores fitted differences when building clusters.
            timer=tic;
            [model,q]=msn_refit(source,y,variant~=3,variant~=5);
            refitTime=toc(timer);
            terms=q.terms; merges=q.merges; blocks=q.groups;
            cost=NaN; before=NaN; accepted=0; it=0; coarse=0;
            fitTime=sourceTime;
            % All three controls are charged for the same source fit.
        else
            timer=tic;
            model=msn_fit(X,y,o);
            fitTime=toc(timer);
            if variant==1, baseline=model.info.objective(end); end
            if variant==2, source=model; sourceTime=fitTime; end
            if variant==11
                assert(abs(model.info.coarse.unrestrictedObjective-baseline)<1e-11*max(1,baseline));
            end
            a=model.info;
            cost=a.objective(end); before=cost; it=a.iterations;
            blocks=0; accepted=0; coarse=0;
            if isfield(a,'coarse')
                c=a.coarse;
                before=c.unrestrictedObjective; accepted=c.accepted;
                blocks=c.blocks; coarse=c.iterations;
                assert(cost<=before && accepted==(cost<before));
            end
        end
        err=[NaN NaN];
        if ~orthogonal
            residual=msn_predict(model,test)-target;
            err=[sqrt(mean(residual.^2)) mean(abs(residual))];
        end
        scores=measure(model.Theta,T,g,E,orthogonal);
        r=r+1;
        rows(r,:)=[seed variant lambda scores err cost before accepted blocks it ...
            coarse fitTime refitTime terms merges];
    end
end
missing=false(size(rows));
missing(ismember(rows(:,2),3:5),17:18)=true;
if orthogonal, missing(:,15:16)=true; end
assert(all(isnan(rows(missing))) && all(isfinite(rows(~missing))));
if ~isempty(file)
    f=fopen(file,'w'); assert(f>=0,'Cannot create output file.');
    closeFile=onCleanup(@()fclose(f)); %#ok<NASGU>
    fprintf(f,'%s\n',strjoin(names,','));
    for i=1:size(rows,1)
        fprintf(f,'%.0f,%s',rows(i,1),variants{rows(i,2)});
        fprintf(f,',%.17g',rows(i,3:end)); fprintf(f,'\n');
    end
end
end

function [X,y,g,T,E]=fixture(seed)
rng(seed,'twister');
X=repmat([1 1 1 1;1 -1 1 -1;1 1 -1 -1;1 -1 -1 1],4,1);
g=[ones(8,1);2*ones(8,1)];
[i,j]=find(triu(g==g',1));
E=[i j;1 9];
z=1.5+rand(3,1);
A=[z(1) z(1);z(2) -z(2);0 z(3);0 0];
T=A(:,g);
y=sum(X.*T',2)+.1*randn(16,1);
end

function E=connect(E,n)
A=sparse(E(:,1),E(:,2),1,n,n);
[perm,~,cuts]=dmperm(A+A'+speye(n));
for c=1:numel(cuts)-2
    i=perm(cuts(c)+randi(cuts(c+1)-cuts(c))-1);
    j=perm(cuts(c+1)+randi(cuts(c+2)-cuts(c+1))-1);
    E(end+1,:)=sort([i j]); %#ok<AGROW>
end
end

function scores=measure(W,T,g,E,orthogonal)
pairs=triu(true(numel(g)),1);
if ~orthogonal
    pairs(sub2ind(size(pairs),E(:,1),E(:,2)))=false;
end
[i,j]=find(pairs);
same=g(i)==g(j);
dist=sqrt(sum((W(:,i)-W(:,j)).^2,1));
if orthogonal
    active=any(W,2); support=W~=0;
    level=.05; close=dist<=.05;
else
    mag=sqrt(sum(W.^2,2));
    active=mag>.1*mean(mag);
    level=.1*mean(abs(W(:))); support=abs(W)>level;
    close=dist<=.1*mean(dist);
end
a=i(~same); b=j(~same);
target=T(:,a)~=0 & T(:,a)==T(:,b);
shared=abs(W(:,a))>level & abs(W(:,b))>level & abs(W(:,a)-W(:,b))<=level;
% A pair of identical whole columns is not a feature-specific match.
exact=W(:,a)~=0 & W(:,a)==W(:,b) & any(W(:,a)~=W(:,b),1);
local=T==0 & any(T,2);
hits=local & W==0 & any(W,2);
scores=[f1(active,any(T,2)),f1(support,T~=0),f1(close,same),f1(shared,target), ...
    norm(W-T,'fro')/norm(T,'fro'),f1(W~=0,T~=0),nnz(hits),nnz(local), ...
    nnz(W==0 & T~=0),nnz(T),f1(exact,target)];
end

function value=f1(a,b)
value=2*nnz(a(:)&b(:))/max(1,nnz(a)+nnz(b));
end
