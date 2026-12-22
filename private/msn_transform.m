function [Z,t]=msn_transform(X,t,y,o)
% Fit the feature map once, then reuse only training statistics.
fit=nargin>2;
if fit
    t=struct('map',o.map,'columns',1:size(X,2),'width',size(X,2));
end
if size(X,2)~=t.width, error('MSN:Width','Feature counts must agree.'); end
X=double(X);
text=any(strcmp(t.map,{'tfidf','binary','logcount'}));
if text
    if any(nonzeros(X(:,t.columns))<0), error('MSN:Counts','Text transforms require nonnegative inputs.'); end
    if fit
        df=full(sum(X>0,1));
        t.weight=log((1+size(X,1))./(df+1))+1;
        if strcmp(t.map,'logcount'), t.weight=ones(size(df)); end
        if isfinite(o.maxFeatures) && o.maxFeatures<size(X,2)
            % Training-only contrast, damped for rare terms.
            score=abs(full((y-mean(y))'*(X>0)))./sqrt(df+4);
            [~,idx]=sort(score,'descend');
            t.columns=sort(idx(1:o.maxFeatures));
        end
    end
    % Keep only weights used by the fitted map. Also support previously
    % saved models, whose weight vector spanned all input columns.
    if fit || numel(t.weight)~=numel(t.columns)
        t.weight=t.weight(t.columns);
    end
    Z=X(:,t.columns);
    if strcmp(t.map,'binary'), Z=double(Z>0); else, Z=log1p(full(Z)); end
    Z=full(Z).*t.weight;
    Z=4*Z./max(sqrt(sum(Z.^2,2)),eps);
else
    if fit && o.maxFeatures<size(X,2)
        score=abs(full((y-mean(y))'*X))./max(full(std(X,0,1)),eps);
        % Resolve numerical ties at the cutoff by original column index.
        % Dot products on discrete features can differ by a few ulps.
        [ranked,idx]=sort(score,'descend');
        cut=ranked(o.maxFeatures);
        if ~isfinite(ranked(1))
            error('MSN:Scale','Nonfinite screening score. Rescale the input.');
        end
        delta=32*eps(cut);
        higher=idx(ranked-cut>delta);
        tied=find(abs(score-cut)<=delta);
        t.columns=sort([higher,tied(1:o.maxFeatures-numel(higher))]);
    end
    Z=full(X(:,t.columns));
    if strcmp(t.map,'logscale')
        if fit, t.unit=max(median(abs(Z),1),eps); end
        Z=asinh(Z./t.unit);
    end
end
if fit
    t.center=zeros(1,size(Z,2)); t.scale=ones(1,size(Z,2));
    if o.standardize && ~text
        if o.intercept, t.center=mean(Z,1); end
        t.scale=std(Z,0,1);
        t.scale(t.scale<eps)=1;
    end
end
Z=(Z-t.center)./t.scale;
if any(~isfinite(Z(:))), error('MSN:Scale','Nonfinite transformed values.'); end
end
