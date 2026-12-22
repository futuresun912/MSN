function [model,init,which,seconds]=msn_select(X,y,V,z,family,profile)
%MSN_SELECT Tune on validation data only. Inputs have no test partition.
% A regression support refit rebuilds both the graph and initializer.
if nargin<6, profile='classic'; end
profile=validatestring(profile,{'classic','anchored'});
grid=msn_grid(family);
anchored=strcmp(profile,'anchored');
regression=strcmp(family,'regression');
if anchored
    if regression
        % A ridge loss averaged over samples gives a more strongly shrunk
        % starting point. Never include patient IDs in the design.
        extra=grid{1};
        extra.map='logscale';
        extra.ridge=size(X,1);
        extra.lambda1=1e-3;
        extra.lambda2=1e-3;
        grid{end+1}=extra;
    elseif strcmp(family,'text')
        grid{2}.lambda1=1e-4;
        grid{2}.lambda2=1e-4;
        grid{2}.ridge=10;
    end
    for j=1:numel(grid)
        grid{j}.anchor=.1;
        grid{j}.maxIter=120;
        grid{j}.sparseTheta=~regression;
        if strcmp(family,'text')
            grid{j}.accelerate=true;
            grid{j}.maxIter=200;
        end
    end
end
if isempty(z) && numel(grid)>1
    error('MSN:Validation','Multiple configurations require validation labels.');
end
best=Inf;
for i=1:numel(grid)
    [candidate,warm,elapsed,cost]=trial(X,y,V,z,grid{i});
    if cost<best
        init=warm; model=candidate; best=cost; which=i; seconds=elapsed;
    end
end
if anchored && regression
    % Rank once by fitted row norm. Compare fresh restricted fits against
    % the same validation optimum, without accumulating a tolerance per step.
    [~,order]=sort(sum(model.Theta.^2,2),'descend');
    d=size(X,2);
    widths=unique(max(1,floor(d*[.9 .75 .5])));
    cutoff=1.005*best;
    for w=reshape(sort(widths,'descend'),1,[])
        if w>=d, continue; end
        o=grid{which};
        o.support=sort(order(1:w));
        [candidate,warm,elapsed,cost]=trial(X,y,V,z,o);
        if cost<=cutoff
            model=candidate;
            init=warm;
            seconds=elapsed;
            best=min(best,cost);
            cutoff=1.005*best;
        end
    end
end
end

function [m,w,elapsed,cost]=trial(X,y,V,z,o)
timer=tic;
[m,w]=msn_fit(X,y,o);
elapsed=toc(timer);
if isempty(z)
    if ~isempty(V), error('MSN:Validation','Missing validation targets.'); end
    cost=0;
    return
end
[~,s]=msn_predict(m,V);
measures=msn_metrics(z,s,m.options.task);
if strcmp(m.options.task,'classification')
    cost=-mean(measures);
else
    cost=mean(measures);
end
end
