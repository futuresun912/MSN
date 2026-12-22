function [W_train,stats,model]=MSN_Lasso(data,target,hp)
%MSN_LASSO Compatibility entry point for preprocessed data, using the new solver.
[model,W_train,V]=msn_legacy(data,target,hp,false);
stats=struct('obj',model.info.objective);
if isempty(V), return; end
[pred,score]=msn_predict(model,V);
stats.yva_pred=score;
if ~isfield(target,'y_val') || isempty(target.y_val), return; end
y=double(target.y_val(:));
if numel(y)~=numel(score), error('MSN:Length','Invalid validation length.'); end
if isempty(model.classes)
    s=msn_metrics(y,score,'regression');
    stats.rmse=s(1); stats.mae=s(2);
    stats.nmse=NaN; stats.ev=NaN;
    if var(y)>0
        stats.nmse=mean((y-score).^2)/var(y);
        stats.ev=1-var(y-score)/var(y);
    end
    stats.metric_list={'RMSE','MAE','NMSE','EV'};
else
    if any(~ismember(y,model.classes)), error('MSN:Classes','Unknown validation class.'); end
    stats.acc=mean(pred==y);
    stats.auc=NaN;
    if numel(unique(y))==2
        s=msn_metrics(y,score,'classification');
        stats.auc=s(2);
    end
    stats.metric_list={'ACC','AUC'};
end
end
