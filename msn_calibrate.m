function [out,report]=msn_calibrate(model,V,y)
%MSN_CALIBRATE Blend local and mean coefficients on separate validation data.
% Call after fitting a regression model. Pass validation rows and their
% targets, keeping test rows separate. The model's coefficients stay fixed.
% Minimize validation MSE subject to no increase in validation MAE
% from the local predictor. This constraint is not a test guarantee.
% The validation rows and targets are not retained in the returned model.
if ~strcmp(model.options.task,'regression')
    error('MSN:Calibration','Only regression models support this calibration.');
end
validateattributes(V,{'numeric','logical'},{'real','finite','2d','nonempty'});
validateattributes(y,{'numeric','logical'},{'vector','real','finite','numel',size(V,1)});
y=full(double(y(:)));
if isfield(model,'calibration'), model=rmfield(model,'calibration'); end
local=msn_predict(model,V);
% Evaluate the other endpoint through the same prediction API. This also
% handles feature screening, the intercept and any global residual term.
out=model;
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
