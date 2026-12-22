function s=msn_metrics(y,score,task)
%MSN_METRICS [ACC AUC] for binary margins, [RMSE MAE] for regression.
validateattributes(y,{'numeric','logical'},{'vector','nonempty','finite','real'});
validateattributes(score,{'numeric'},{'vector','numel',numel(y),'finite','real'});
y=double(y(:)); score=double(score(:));
task=validatestring(task,{'classification','regression'});
if strcmp(task,'regression')
    e=score-y;
    s=[sqrt(mean(e.^2)),mean(abs(e))];
else
    levels=unique(y);
    if numel(levels)~=2, error('MSN:AUC','AUC requires two classes.'); end
    positive=y==levels(2);
    [~,~,group]=unique(score);
    counts=accumarray(group,1);
    mid=cumsum(counts)-(counts-1)/2;
    np=sum(positive); nn=numel(y)-np;
    auc=(sum(mid(group(positive)))-np*(np+1)/2)/(np*nn);
    s=[mean(positive==(score>=0)),auc];
end
end
