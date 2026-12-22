function [out,report]=msn_calibrate(model,V,y,mode)
%MSN_CALIBRATE Blend local and mean coefficients on separate validation data.
% Call after fitting a regression model. Pass validation rows and their
% targets, keeping test rows separate. The model's coefficients stay fixed.
% With three inputs minimize validation MSE subject to no increase in validation MAE
% from the local predictor. This constraint is not a test guarantee.
% The validation rows and targets are not retained in the returned model.
% 'adaptive' compares alternative local predictions by RMSE + MAE.
% This option does not impose a separate constraint on each metric.
if nargin<4, mode='classic'; end
mode=validatestring(mode,{'classic','adaptive'});
if ~strcmp(model.options.task,'regression')
    error('MSN:Calibration','Only regression models support this calibration.');
end
validateattributes(V,{'numeric','logical'},{'real','finite','2d','nonempty'});
validateattributes(y,{'numeric','logical'},{'vector','real','finite','numel',size(V,1)});
y=full(double(y(:)));
if isfield(model,'calibration'), model=rmfield(model,'calibration'); end
cache=[];
if strcmp(mode,'adaptive')
    cache=containers.Map('KeyType','char','ValueType','any');
end
local=msn_predict(model,V,cache);
out=model;
if strcmp(mode,'adaptive')
    [report,mixed,center]=msn_calibration_candidates(model,V,y,local,cache);
    report.validationCount=numel(y);
    report.localMSE=mean((local-y).^2);
    report.localMAE=mean(abs(local-y));
    report.meanMSE=mean((center-y).^2);
    report.meanMAE=mean(abs(center-y));
    report.calibratedMSE=mean((mixed-y).^2);
    report.calibratedMAE=mean(abs(mixed-y));
    if ~all(isfinite([report.gainSE report.calibratedMSE report.meanMSE report.localMSE]))
        error('MSN:Calibration','Nonfinite validation loss. Check data scale.');
    end
    out.calibration=report;
    return
end
% Evaluate the other endpoint through the same prediction API. This also
% handles feature screening, the intercept and any global residual term.
out.calibration=struct('localWeight',0);
center=msn_predict(out,V);
direction=local-center;
scale=max(abs(direction));
if scale==0
    weight=1;
else
    v=direction/scale;
    weight=max(0,min(1,(v'*(y-center))/(v'*v)/scale));
end
if ~isfinite(weight), error('MSN:Calibration','Nonfinite weight. Check data scale.'); end
% MAE is convex along the line segment. If the least-squares optimum
% violates the MAE constraint, bisect toward the feasible local endpoint.
leastSquares=weight;
limit=mean(abs(local-y));
if weight<1 && mean(abs((1-weight)*center+weight*local-y))>limit
    left=weight; right=1;
    for it=1:40
        mid=(left+right)/2;
        if mean(abs((1-mid)*center+mid*local-y))<=limit
            right=mid;
        else
            left=mid;
        end
    end
    weight=right;
end
mixed=(1-weight)*center+weight*local;
report=struct('localWeight',weight,'leastSquaresWeight',leastSquares, ...
    'validationCount',numel(y),'localMSE',mean((local-y).^2), ...
    'meanMSE',mean((center-y).^2),'calibratedMSE',mean((mixed-y).^2), ...
    'localMAE',limit,'calibratedMAE',mean(abs(mixed-y)));
out.calibration=report;
end
