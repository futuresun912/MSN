function [scores,ties]=msn_graph_scores(W,T,g,E,orthogonal)
%MSN_GRAPH_SCORES Score a simulated problem after fitting and prediction.
% Exclude all observed training links from masked graph comparisons.
g=g(:);
E=sort(E,2);
pairs=triu(true(numel(g)),1);
if ~orthogonal
    pairs(sub2ind(size(pairs),E(:,1),E(:,2)))=false;
end
[i,j]=find(pairs);
same=g(i)==g(j);
dist=sqrt(sum((W(:,i)-W(:,j)).^2,1));
if orthogonal
    active=any(W,2); support=W~=0;
    level=.05; close=dist<=.05;
else
    mag=sqrt(sum(W.^2,2));
    active=mag>.1*mean(mag);
    level=.1*mean(abs(W(:))); support=abs(W)>level;
    close=dist<=.1*mean(dist);
end
a=i(~same); b=j(~same);
target=T(:,a)~=0 & T(:,a)==T(:,b);
shared=abs(W(:,a))>level & abs(W(:,b))>level & abs(W(:,a)-W(:,b))<=level;
% A pair of identical whole columns is not a feature-specific match.
exact=W(:,a)~=0 & W(:,a)==W(:,b) & any(W(:,a)~=W(:,b),1);
if nargout>1
    % Restrict false ties to truly nonzero, unequal effects. All fitted
    % ties (including spurious ones at true zeros) count in exact F1.
    eligible=T(:,a)~=0 & T(:,b)~=0;
    ties=[nnz(eligible) nnz(exact & eligible & ~target) ...
        nnz(exact & target) nnz(exact) nnz(target)];
end
local=T==0 & any(T,2);
hits=local & W==0 & any(W,2);
scores=[f1(active,any(T,2)),f1(support,T~=0),f1(close,same),f1(shared,target), ...
    norm(W-T,'fro')/norm(T,'fro'),f1(W~=0,T~=0),nnz(hits),nnz(local), ...
    nnz(W==0 & T~=0),nnz(T),f1(exact,target)];
end

function value=f1(a,b)
value=2*nnz(a(:)&b(:))/max(1,nnz(a)+nnz(b));
end
