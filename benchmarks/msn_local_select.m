function [model,selection,candidates]=msn_local_select(X,y,V,z)
%MSN_LOCAL_SELECT Calibrated MSN22 with validation-guarded slope budgets.
% Call only with training and validation rows. For a hard budget use
% msn_fit with localBudget directly. The guard here can choose a dense fit.
% candidates{1} is the compact baseline with adaptive prediction.
timer=tic;
[b,~,config]=msn_select(X,y,V,z,'regression','compact');
baseTime=toc(timer);
d=numel(b.transform.columns);
budgets=unique(max(1,round(d*[1 .75 .60])),'stable');
candidates=cell(size(budgets));
loss=zeros(numel(budgets),2);
time=zeros(size(budgets));
chosen=1;
cache=containers.Map('KeyType','char','ValueType','any');
for j=1:numel(budgets)
    timer=tic;
    if j==1
        m=b;
    else
        o=b.options; o.localBudget=budgets(j);
        m=msn_fit(X,y,o,cache);
    end
    [candidates{j},q]=msn_calibrate(m,V,z,'adaptive');
    time(j)=toc(timer);
    loss(j,:)=[sqrt(q.calibratedMSE) q.calibratedMAE];
    % All comparisons use the original baseline. Never accumulate slack.
    if m.info.converged && all(loss(j,:)<=1.01*loss(1,:))
        chosen=j;
    end
end
model=candidates{chosen};
selection=struct('config',config,'budgets',budgets,'validation',loss, ...
    'selected',chosen,'searchSeconds',baseTime,'candidateSeconds',time);
end
