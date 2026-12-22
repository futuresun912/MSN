function [W,work]=msn_coarse(X,y,edges,mult,rowCost,edgeCost,o)
%MSN_COARSE Propose a joint move for a small MSN11 regression graph.
% Tie columns connected by chains of triangles. Keep every original edge
% in the objective, including bridges and directed repetitions. No fitted
% labels, group IDs or caller-supplied coefficient start enter the proposal.
[d,n]=size(X);
A=sparse(edges(:,1),edges(:,2),1,n,n);
A=A+A';
[perm,~,cuts]=dmperm(A.*(A*A)+speye(n));
count=diff(cuts);
h=numel(count);
W=[];
work=struct('blocks',h,'iterations',0,'accepted',false,'bestStep',0,'droppedRows',0);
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
G=(Z'*Z)/n;
z=full(Z'*y')/n;
step=1/max(norm(G,1),eps);
U=zeros(d,h); V=U; t=1;
values=zeros(o.coarseIter,1);
best=Inf;
for it=1:o.coarseIter
    L=V-step*reshape(G*V(:)-z,d,h);
    % Start at zero. Use the first loss step for the initial slopes to
    % avoid the large smoothed derivative at an entirely inactive row.
    if it==1, V=L; end
    weight=.5*rowCost./sqrt(abs(V)*count'+o.epsilon);
    if o.intercept, weight(end)=0; end
    if isempty(i)
        P=sign(L).*max(0,abs(L)-step*weight.*count);
    else
        % One block sweep on the local weighted absolute-value problem.
        link=.5*cost./sqrt(sum(abs(V(:,i)-V(:,j)),1)+o.epsilon);
        P=V;
        for c=1:h
            use=(i==c | j==c);
            other=i(use)+j(use)-c;
            [knots,order]=sort([zeros(d,1) P(:,other)],2);
            a=step*[weight*count(c) repmat(link(use),d,1)];
            a=a((1:d)'+d*(order-1));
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
