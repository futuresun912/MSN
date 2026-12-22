function [rule,pred]=msn_calibration_candidates(model,V,y,local,center,cache)
% Compare blends using the validation set, never a test response.
o=model.options;
[w,best,se]=msn_blend(center,local,y);
rule=struct('localWeight',w,'predictor','weber','distancePower',0);
chosen=local;
Z=msn_transform(V,model.transform);
T=full(model.Theta(model.transform.columns,:));
if o.intercept
    T=[T;model.bias'];
end
gate=msn_site_gate(model);
id=[]; dist=[];
if ~isempty(gate)
    % Exact coefficient sites yield a separate probabilistic alternative.
    candidates=struct('predictor','sites','distancePower',0,'gate',gate);
else
    [id,dist]=msn_query_distances(model.training,Z,o.neighbors,cache);
    candidates=struct('predictor','distance','distancePower',{1,2,4});
end
if o.intercept, Z=[Z ones(size(Z,1),1)]; end
offset=Z*model.globalW;
for trial=candidates
    endpoint=offset+msn_interpolate(T,Z,trial,id,dist);
    [w,value,uncertainty]=msn_blend(center,endpoint,y);
    if value<best-32*eps(best)
        rule=trial;
        rule.localWeight=w;
        chosen=endpoint;
        best=value;
        se=uncertainty;
    end
end
% Prefer the simpler mean when the apparent gain is small, but never
% worsen the combined validation score relative to the original Weber fit.
pooled=sqrt(mean((center-y).^2))+mean(abs(center-y));
original=sqrt(mean((local-y).^2))+mean(abs(local-y));
if rule.localWeight==0 || (pooled<=original+32*eps(original) && pooled-best<=se+32*eps(pooled))
    rule=struct('localWeight',0,'predictor','mean','distancePower',0);
end
pred=rule.localWeight*chosen+(1-rule.localWeight)*center;
rule.candidateGain=max(0,pooled-best);
rule.gainSE=se;
end
