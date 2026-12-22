function metrics = msn_recovery_scores(W,truth,group,edges)
% A relative threshold diagnoses near zeros without changing prediction.
n = numel(group);
magnitude = sqrt(sum(W.^2,2));
rows = magnitude > .1*mean(magnitude);
level = .1*mean(abs(W(:)));
active = abs(W)>level;
% Evaluate sample fusion on omitted links and between-group negatives.
pairs = triu(true(n),1);
pairs(sub2ind([n n],edges(:,1),edges(:,2))) = false;
[i,j] = find(pairs);
same = group(i)==group(j);
assert(nnz(same)==126 && nnz(~same)==675);
distance = sqrt(sum((W(:,i)-W(:,j)).^2,1));
clusterF1 = f1(distance<=.1*mean(distance),same);
% Count equal nonzeros on pairs of different groups. A shared zero
% cannot improve recovery of the truly shared coefficients.
i = i(~same);
j = j(~same);
shared = truth(:,i)~=0 & truth(:,i)==truth(:,j);
assert(nnz(shared)==900);
estimated = active(:,i) & active(:,j) & abs(W(:,i)-W(:,j))<=level;
metrics = [f1(rows,any(truth,2)) f1(active,truth~=0) clusterF1 ...
    f1(estimated,shared) norm(W-truth,'fro')/norm(truth,'fro') ...
    1-mean(rows) 1-mean(active(:)) nnz(W==0)/numel(W)];
end

function score = f1(predicted,actual)
score = 2*nnz(predicted(:) & actual(:))/max(1,nnz(predicted)+nnz(actual));
end
