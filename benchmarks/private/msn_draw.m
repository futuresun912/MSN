function [X,y,group,V,v,T,t,truth,edges,weights]=msn_draw(seed,shift,multiplier)
%MSN_DRAW Reconstructed Section 7.1 problem. Caller restores RNG state.
if nargin<2, shift=0; end
if nargin<3, multiplier=1; end
rng(double(seed),'twister');
% Reading Fig. 3(a) from top to bottom, active blocks overlap by two
% coordinates. The overlapping coefficients are exactly shared.
weights = zeros(15,3);
draw = randn(11,1);
for g = 1:3
    active = (3*g):(3*g+4);
    weights(active,g) = draw(active-2);
end
% Optional negative control. Preserve support and the random draws,
% but change the middle group's overlapping nonzero coefficients.
overlap=weights(:,2)~=0 & (weights(:,1)~=0 | weights(:,3)~=0);
% A vector allows some of the four effects to remain exactly shared.
weights(overlap,2)=multiplier(:).*weights(overlap,2);
[X,y,group] = sample(weights,15,shift);
[V,v] = sample(weights,20,shift);
[T,t] = sample(weights,20,shift);
truth = weights(:,group);
assert(nnz(truth)==225 && nnz(any(truth,2))==11);
[a,b] = find(triu(group==group',1));
links = [a b];
assert(size(links,1)==315);
% Remove exactly 40% of the undirected links, without replacement.
edges = links(randperm(size(links,1),189),:);
end

function [X,y,group] = sample(weights,perGroup,shift)
n = perGroup*size(weights,2);
group = reshape(repmat(1:size(weights,2),perGroup,1),[],1);
group = group(randperm(n));
X = randn(n,size(weights,1));
if shift~=0
    % A separate stress test makes the groups predictable from two noisy
    % covariates whose true regression coefficients are both zero.
    angle=2*pi*(group(:)-1)/size(weights,2);
    X(:,1:2)=X(:,1:2)+shift*[cos(angle) sin(angle)];
end
% Interpret N(0, 0.01) as variance 0.01.
y = sum(X.*weights(:,group)',2)+.1*randn(n,1);
end
