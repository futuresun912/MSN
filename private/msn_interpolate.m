function [score,W]=msn_interpolate(T,Z,rule,id,dist)
%MSN_INTERPOLATE Convex combinations of fitted coefficients for regression.
% Z includes the intercept last, if present. Keep the global term separate.
m=size(Z,1);
if m==0, score=zeros(0,1); W=zeros(size(T,1),0); return; end
if isfield(rule,'gate')
    g=rule.gate;
    L=(Z(:,g.columns)./g.unit-g.mu)*g.slope+g.offset;
    if any(~isfinite(L(:)))
        error('MSN:Scale','Nonfinite group scores. Check feature scale.');
    end
    mass=exp(L-max(L,[],2));
    weights=mass./sum(mass,2);
    sites=T(:,g.representative);
    score=sum((Z*sites).*weights,2);
    if nargout>1, W=sites*weights'; end
else
    % dist contains squared distances. Restrict a coincident query to
    % exact matches within the chosen neighborhood, with equal weights.
    nearest=min(dist,[],2);
    same=nearest==0;
    hit=dist(same,:)==0;
    dist(same,:)=1;
    mass=(nearest./dist).^rule.distancePower;
    if any(same), mass(same,:)=double(hit); end
    weights=mass./sum(mass,2);
    S=sparse(id(:),repmat((1:m)',size(id,2),1),weights(:),size(T,2),m);
    if nargout>1
        W=T*S;
        score=sum(Z.*W',2);
    else
        % Bound coefficient workspace when the caller only needs scores.
        span=max(1,floor(2^19/size(T,1)));
        score=zeros(m,1);
        for first=1:span:m
            idx=first:min(first+span-1,m);
            score(idx)=sum(Z(idx,:).*(T*S(:,idx))',2);
        end
    end
end
end
