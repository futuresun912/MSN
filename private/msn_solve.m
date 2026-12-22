function [W,info] = msn_solve(X,y,W,edges,o,support)
% Columns are samples. Use the profiled group penalty from Eq. (19).
% A sparse incidence operator replaces all Kronecker and design blocks.
[d,n]=size(X);
limited=nargin>=6 && ~isempty(support);
if limited
    % An affine subspace with frozen zeros. The intercept remains free.
    fixed=[~support;false(1,n)];
end
features=d-double(o.intercept);
if o.mu==0, edges=zeros(0,2); end
if isempty(edges)
    mult=zeros(1,0); edges=zeros(0,2);
else
    [edges,~,index]=unique(sort(edges,2),'rows');
    mult=accumarray(index,1)';
end
m=size(edges,1);
B=sparse(edges(:,1),1:m,ones(1,m),n,m)-sparse(edges(:,2),1:m,ones(1,m),n,m);
% For t=||group||_p the minimum over alpha is gamma*t^r.
r=o.k*o.p/(o.k+o.p);
a=(o.p*o.lambda2/(o.k*o.lambda1))^(1/(o.k+o.p));
gamma=o.lambda1*a^o.k+o.lambda2/a^o.p;
edgeCost=gamma*o.mu*mult;
rowCost=gamma*(1-o.mu);
% Eq. (19) with a scale fixed to one leaves a quadratic penalty.
% Omit the constant lambda1 term for fixed scales throughout the trace.
fixedEdges=any(strcmp(o.fixedAlpha,{'edges','both'}));
fixedRows=any(strcmp(o.fixedAlpha,{'rows','both'}));
if fixedEdges, edgeCost=o.lambda2*o.mu*mult; end
if fixedRows, rowCost=o.lambda2*(1-o.mu); end
if o.coarseIter>0 && (n>512 || d>128 || m==0)
    error('MSN:Coarse','Use a nonempty graph with at most 512 vertices and 128 retained rows including bias.');
end
if o.consensus
    [joint,checkJoint]=msn_consensus(X,y,B,edgeCost,rowCost,o);
    if ~isempty(joint)
        % A feasible dual lower bound certifies this primal candidate on
        % the full graph. Never replace a strictly better initial iterate.
        eta=0;
        classification=strcmp(o.task,'classification');
        old=evaluate(W,edge_norms(W*B));
        links=zeros(1,m);
        [value,~,rows]=evaluate(joint,links);
        if value<=old
            W=joint;
            checkJoint.accepted=true;
            change=(old-value)/max(old,eps);
            info=struct('objective',[old;value],'iterations',1,'converged',true, ...
                'relativeChange',change,'objectiveStable',false,'anchorWeight',0, ...
                'gapBound',checkJoint.gap,'relativeGapBound',checkJoint.relativeGap, ...
                'edgeCount',m,'edgeMultiplicity',sum(mult),'edges',edges,'multiplicity',mult, ...
                'gamma',gamma,'power',r,'rowNorms',rows,'edgeNorms',links,'consensus',checkJoint);
            return
        end
    end
end
% Diagonal dual steps avoid slowing every edge down for a single hub.
% sum_e sigma_e ||v_i-v_j||^2 <= 2 max_i sum_{e~i} sigma_e ||v||^2
% Initially this is bounded by .45/tau ||v||^2 with tau*L <= 1.
L=max(full(sum(X.^2,1)))/n;
classification=strcmp(o.task,'classification');
if classification, L=L/4; end
tau=1/max(L,1e-10);
% Positive anchor adds (eta/2)*||W-W0||_F^2 to the objective.
% o.anchor is dimensionless and measured against the loss curvature bound.
eta=o.anchor/tau;
if eta>0, W0=W; end
degree=full(sum(abs(B),2));
edgeDegree=reshape(max(degree(edges(:,1)),degree(edges(:,2))),1,[]);
sigma=.225./(tau*edgeDegree);
if fixedEdges
    % prox of the conjugate of c*||z||^2, accounting for edge multiplicity.
    % An empty graph produces an empty factor.
    dualShrink=2*edgeCost./(2*edgeCost+sigma);
end
Bt=B';
% Work on whole edges, never splitting the coefficient vector that defines
% a dual ball. A block contains up to two MiB of doubles for most inputs.
span=max(1,floor(2^18/d));
blocks=ceil(m/span);
U=zeros(d,m);
trace=zeros(o.maxIter+1,1);
if blocks<=1
    F=W*B;
    links=edge_norms(F);
    if eta>0, U=start_dual(F,links,edgeCost); end
else
    % Keep one dual array. Regenerate previous differences per block from W
    % to avoid storing a second d-by-m array between iterations.
    groups=cell(1,blocks);
    links=zeros(1,m);
    for b=1:blocks
        idx=(b-1)*span+1:min(m,b*span);
        groups{b}=B(:,idx);
        F=W*groups{b};
        links(idx)=edge_norms(F);
        if eta>0, U(:,idx)=start_dual(F,links(idx),edgeCost(idx)); end
    end
end
[trace(1),res,rows]=evaluate(W,links);
change=Inf;
gap=NaN;
relGap=NaN;
step=tau/(1+o.anchor);
factor=o.anchor;
theta=1;
stopped=false;
for it=1:o.maxIter
    % For r<1, linearize the concave outer power with a finite slope at zero.
    if it==1 || (r<1 && mod(it-1,o.reweightEvery)==0)
        rowWeight=rowCost*r*(rows+o.epsilon).^(r-1);
        if fixedEdges
            bound=dualShrink;
        else
            bound=edgeCost.*(r*(links+o.epsilon).^(r-1));
        end
    end
    V=W-tau*(X.*res+U*Bt);
    if eta>0
        V=(V+factor*W0)/(1+factor);
        if o.accelerate && it>20
            % Let the primal settle first, then increase the dual step to
            % close the remaining fusion slack. The bound is checked at
            % the actual iterate, independently of this step schedule.
            step=tau/(1+factor);
            theta=1/sqrt(1+2*factor);
            tau=tau*theta;
            factor=eta*tau;
            sigma=(.45-.225*tau*L)./(tau*edgeDegree);
        end
    end
    if limited, V(fixed)=0; end
    if rowCost>0
        T=V(1:features,:);
        if fixedRows
            V(1:features,:)=T/(1+2*step*rowCost);
        elseif o.p==2
            V(1:features,:)=T.*max(0,1-step*rowWeight./max(sqrt(sum(T.^2,2)),realmin));
        else
            V(1:features,:)=sign(T).*max(0,abs(T)-step*rowWeight);
        end
    end
    if blocks<=1
        G=V*B;
        if m
            if theta==1
                U=project(U+sigma.*(2*G-F),bound);
            else
                U=project(U+sigma.*((1+theta)*G-theta*F),bound);
            end
        end
        links=edge_norms(G);
        F=G;
    else
        for b=1:blocks
            idx=(b-1)*span+1:min(m,b*span);
            G=V*groups{b};
            if theta==1
                Z=U(:,idx)+sigma(idx).*(2*G-W*groups{b});
            else
                Z=U(:,idx)+sigma(idx).*((1+theta)*G-theta*(W*groups{b}));
            end
            U(:,idx)=project(Z,bound(idx));
            links(idx)=edge_norms(G);
        end
    end
    [trace(it+1),res,rows]=evaluate(V,links);
    if ~isfinite(trace(it+1)), error('MSN:Numerics','Nonfinite objective. Check data scale.'); end
    change=abs(trace(it+1)-trace(it))/max(abs(trace(it)),eps);
    W=V;
    stable=it>=max(2,o.minIter) && change<o.tol && ...
        all(abs(diff(trace(it-1:it+1)))<=o.tol*max(abs(trace(it-1:it)),eps));
    if eta>0
        % Check periodically once stable, and always at the final iterate.
        check=it==o.maxIter || (stable && (it<=10 || mod(it,5)==0));
        if check
            gap=certificate(W,res,links,rows);
            relGap=gap/max(trace(it+1),eps);
        end
        stopped=stable && check && relGap<=o.gapTol;
    else
        stopped=stable;
    end
    if stopped, break; end
end
info=struct('objective',trace(1:it+1),'iterations',it,'converged',stopped, ...
    'relativeChange',change,'objectiveStable',stable, ...
    'anchorWeight',eta,'gapBound',gap,'relativeGapBound',relGap, ...
    'edgeCount',m,'edgeMultiplicity',sum(mult),'edges',edges,'multiplicity',mult, ...
    'gamma',gamma,'power',r,'rowNorms',rows,'edgeNorms',links);
if limited, info.localSupport=support; end
if o.consensus, info.consensus=checkJoint; end
if o.coarseIter>0
    [proposal,work]=msn_coarse(X,y,edges,mult,rowCost,gamma*o.mu,o);
    work.unrestrictedObjective=trace(it+1);
    work.unrestrictedStable=stable;
    work.candidateObjective=NaN;
    if ~isempty(proposal)
        % Independent acceptance test on the full sample graph.
        trialLinks=edge_norms(proposal*B);
        [value,~,trialRows]=evaluate(proposal,trialLinks);
        work.candidateObjective=value;
        if isfinite(value) && value<trace(it+1)
            W=proposal;
            info.edgeNorms=trialLinks;
            info.rowNorms=trialRows;
            info.objective(end+1)=value;
            info.relativeChange=(trace(it+1)-value)/max(abs(trace(it+1)),eps);
            % Stability of the previous point cannot certify a new point.
            info.converged=false;
            info.objectiveStable=false;
            work.accepted=true;
        end
    end
    info.coarse=work;
end
    function dual=start_dual(diff,mag,cost)
        % A support point of the dual ball when the edge is nonzero.
        mag(mag==0)=1;
        dual=(diff./mag).*cost;
    end
    function boundValue=certificate(A,grad,edge,row)
        % Linearize the loss, retaining the anchor quadratic exactly.
        % Use the current feasible edge dual and choose the row dual that
        % maximizes this lower bound. The remaining quadratic has Hessian
        % eta*I, hence its minimum is available without another solve.
        edgeGrad=U*Bt;
        R=X.*grad+edgeGrad+eta*(A-W0);
        % The lower bound minimizes over the free coordinates only.
        % Normals on the fixed coordinates have zero primal pairing.
        if limited, R(fixed)=0; end
        Q=eta*A(1:features,:)-R(1:features,:);
        Q=Q.*min(1,rowCost./max(sqrt(sum(Q.^2,2)),realmin));
        R(1:features,:)=R(1:features,:)+Q;
        edgeSlack=max(0,sum(edgeCost.*edge)-sum(sum(edgeGrad.*A)));
        rowSlack=sum(max(0,rowCost*row-sum(Q.*A(1:features,:),2)));
        boundValue=edgeSlack+rowSlack+sum(R(:).^2)/(2*eta);
    end
    function out=project(P,limit)
        if fixedEdges
            out=P.*limit;
        elseif o.p==2
            out=P.*min(1,limit./max(sqrt(sum(P.^2,1)),realmin));
        else
            out=max(-limit,min(limit,P));
        end
    end
    function normPerEdge=edge_norms(D)
        if o.p==2
            normPerEdge=sqrt(sum(D.^2,1));
        else
            normPerEdge=sum(abs(D),1);
        end
    end
    function [objective,residual,row]=evaluate(A,edge)
        z=sum(X.*A,1);
        if classification
            loss=mean(max(z,0)-y.*z+log1p(exp(-abs(z))));
            residual=(.5+.5*tanh(z/2)-y)/n;
        else
            loss=.5*mean((z-y).^2);
            residual=(z-y)/n;
        end
        if eta>0, loss=loss+.5*eta*sum((A(:)-W0(:)).^2); end
        if o.p==2
            row=sqrt(sum(A(1:features,:).^2,2));
        else
            row=sum(abs(A(1:features,:)),2);
        end
        if r==1
            rowTerm=row;
            if fixedRows, rowTerm=row.^2; end
            if fixedEdges, edge=edge.^2; end
            objective=loss+rowCost*sum(rowTerm)+sum(edgeCost.*edge);
        else
            objective=loss+rowCost*sum((row+o.epsilon).^r-o.epsilon^r) ...
                +sum(edgeCost.*((edge+o.epsilon).^r-o.epsilon^r));
        end
    end
end
