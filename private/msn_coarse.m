function [W,work]=msn_coarse(X,y,edges,mult,rowCost,edgeCost,o)
%MSN_COARSE Propose a joint move for a small MSN11 regression graph.
% Tie columns within blocks of the training graph. Keep every original edge
% in the objective, including bridges and directed repetitions. No fitted
% labels, group IDs or caller-supplied coefficient start enter the proposal.
[d,n]=size(X);
A=sparse(edges(:,1),edges(:,2),1,n,n);
A=A+A';
steps=0;
if strcmp(o.coarseGraph,'diffusion')
    [perm,cuts,steps]=msn_diffuse(A);
else
    [perm,~,cuts]=dmperm(A.*(A*A)+speye(n));
end
count=diff(cuts);
h=numel(count);
W=[];
work=struct('graphSteps',steps,'blocks',h,'iterations',0,'accepted',false,'bestStep',0,'droppedRows',0, ...
    'joint',false,'faceSearch',false,'faceSteps',0,'rankSkips',0);
if h==n, return; end
id=zeros(1,n);
for c=1:h, id(perm(cuts(c):cuts(c+1)-1))=c; end
M=sparse(id(edges(:,1)),id(edges(:,2)),mult,h,h);
[i,j,v]=find(triu(M+M',1));
cost=edgeCost*reshape(v,1,[]);
% The design acts on vec(U), U with d rows and one column per block.
% G has h diagonal blocks. Its one-norm bounds the loss curvature.
row=repmat(1:n,d,1);
col=(1:d)'+d*(id-1);
Z=sparse(row(:),col(:),X(:),n,d*h);
if ismember(o.coarseSearch,{'shared','independent','adaptive','feature'}) && h<=5 && d*h<=128 && n>3
    [P,path]=msn_pursuit(Z,y,count,i,j,cost,rowCost,o);
    work.pursuit=path;
    if ~isempty(P)
        W=P(:,id);
        work.bestStep=path.selected;
        work.iterations=numel(path.aicc);
        return
    end
end
% Cache the neighbor sets and their indices once per connected sweep.
work.joint=strcmp(o.coarseSearch,'joint') && ~isempty(i) && h<=4;
if work.joint
    prox=msn_cut_prox(h,i,j);
elseif ~isempty(i)
    incident=cell(1,h);
    neighbor=cell(1,h);
    for c=1:h
        use=find(i==c | j==c);
        incident{c}=use;
        neighbor{c}=i(use)+j(use)-c;
    end
    zero=zeros(d,1); one=ones(d,1); offset=(1:d)'-d;
end
G=(Z'*Z)/n;
z=full(Z'*y')/n;
% The optional active-face search assumes the contracted graph has no
% remaining links. Bound the dimension of its dense Cholesky factors.
work.faceSearch=o.accelerate && isempty(i) && d*h<=128;
if work.faceSearch
    G=full(G);
    scale=1./sqrt(max(diag(G),eps));
    curvature=norm(scale.*G.*scale',2);
    step=reshape(scale.^2/max(curvature,1),d,h);
else
    step=1/max(norm(G,1),eps);
end
U=zeros(d,h); V=U; t=1;
values=zeros(o.coarseIter,1);
best=Inf;
for it=1:o.coarseIter
    L=V-step.*reshape(G*V(:)-z,d,h);
    % Start at zero. Use the first loss step for the initial slopes to
    % avoid the large smoothed derivative at an entirely inactive row.
    if it==1, V=L; end
    weight=.5*rowCost./sqrt(abs(V)*count'+o.epsilon);
    if o.intercept, weight(end)=0; end
    if isempty(i)
        P=sign(L).*max(0,abs(L)-step.*weight.*count);
        if work.faceSearch && it>=4 && nnz(P)>0
            % On the current support and signs, the weighted absolute
            % penalty is linear. Follow the penalized quadratic solution
            % to the first sign change. Keep the proximal step on
            % singular or nearly dependent columns.
            idx=find(P(:));
            [R,flag]=chol(G(idx,idx));
            if flag==0 && min(diag(R))>sqrt(eps)*max(diag(R))
                a=P(:); a=a(idx);
                slope=weight.*count;
                rhs=z(idx)-sign(a).*reshape(slope(idx),[],1);
                proposal=R\(R'\rhs);
                crosses=proposal.*a<=0;
                alpha=1;
                if any(crosses)
                    alpha=min(a(crosses)./(a(crosses)-proposal(crosses)));
                end
                if alpha>=.1 && all(isfinite(proposal))
                    P(idx)=sign(a).*max(0,sign(a).*(a+alpha*(proposal-a)));
                    t=1;
                    work.faceSteps=work.faceSteps+1;
                end
            else
                work.rankSkips=work.rankSkips+1;
            end
        end
    elseif work.joint
        link=.5*cost./sqrt(sum(abs(V(:,i)-V(:,j)),1)+o.epsilon);
        P=prox(L,step*weight.*count,step*link);
    else
        % One block sweep on the local weighted absolute-value problem.
        link=.5*cost./sqrt(sum(abs(V(:,i)-V(:,j)),1)+o.epsilon);
        P=V;
        for c=1:h
            [knots,order]=sort([zero P(:,neighbor{c})],2);
            a=step*[weight*count(c) link(one,incident{c})];
            a=a(offset+d*order);
            % Minimize (u-L)^2/2 + sum_l a_l |u-knot_l|. The slope
            % jumps by 2*a_l at each sorted knot, including zero.
            u=L(:,c)+sum(a,2);
            for k=1:size(a,2)
                u=max(u-2*a(:,k),min(knots(:,k),u));
            end
            P(:,c)=u;
        end
    end
    active=P(1:d-o.intercept,:);
    val=.5*mean((Z*P(:)-y').^2)+ ...
        rowCost*sum(sqrt(abs(active)*count'+o.epsilon)-sqrt(o.epsilon)) ...
        +sum(cost.*(sqrt(sum(abs(P(:,i)-P(:,j)),1)+o.epsilon)-sqrt(o.epsilon)));
    if ~isfinite(val), break; end
    values(it)=val;
    if val<best
        best=val; winner=P; work.bestStep=it;
    end
    if it>=5 && all(abs(diff(values(it-2:it)))<1e-8*max(val,eps)), break; end
    % Momentum is heuristic. Restart on a reversal and retain the best
    % candidate, since even a restarted path need not be monotone.
    if sum(sum((V-P).*(P-U)))>0, t=1; end
    next=(1+sqrt(1+4*t*t))/2;
    V=P+(P-U)*((t-1)/next);
    U=P; t=next;
end
work.iterations=it;
if work.bestStep==0, return; end
% A tangent at a small nonzero row can miss the lower minimum at zero.
% Test whole-row deletions with the actual penalty and squared loss.
% The intercept, if present, is never a feature-deletion candidate.
W=winner(:,id);
residual=sum(W.*X,1)-y;
links=sum(abs(winner(:,i)-winner(:,j)),1);
for f=1:d-o.intercept
    if ~any(winner(f,:)), continue; end
    part=X(f,:).*W(f,:);
    left=max(0,links-abs(winner(f,i)-winner(f,j)));
    delta=.5*mean(part.*(part-2*residual)) ...
        -rowCost*(sqrt(sum(abs(W(f,:)))+o.epsilon)-sqrt(o.epsilon)) ...
        +sum(cost.*(sqrt(left+o.epsilon)-sqrt(links+o.epsilon)));
    if delta<0
        W(f,:)=0; residual=residual-part; links=left;
        work.droppedRows=work.droppedRows+1;
    end
end
end
