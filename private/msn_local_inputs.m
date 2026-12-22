function [Z,fixed,anchor]=msn_local_inputs(model,Z,id)
% Freeze omitted coordinates at the closest training site. Neighbors are
% already selected. No held-out responses enter the affine intercept.
anchor=model.training(id(:,1),:);
fixed=~model.info.localSupport(:,id(:,1))';
Z(fixed)=anchor(fixed);
end
