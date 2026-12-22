function [P,s]=msn_pursuit(Z,y,count,i,j,cost,rowCost,o)
%MSN_PURSUIT Grow a nested sequence of small coefficient subspaces.
n=numel(y); h=numel(count); d=size(Z,2)/h;
Z=full(Z);
y=y(:); i=i(:); j=j(:); cost=cost(:);
% A column of the basis selects one feature in one or more blocks.
% First select terms separately. Sharing cannot recruit a new feature.
free=d*h; norms=sum(Z.^2,1);
limit=min([o.coarseIter,free,n-3]);
active=zeros(free,0); u=zeros(free,1);
budget=min(o.coarseIter,3*limit-2);
best=Inf; P=[];
score=Inf(1,budget); trace=nan(1,budget); terms=zeros(1,budget);
base=max(realmin,eps*sum(y.^2));
prev=.5*mean(y.^2); k=0; chosen=0; support=[];
for t=1:limit
    ids=find(~any(active,2));
    C=zeros(free,numel(ids));
    C(sub2ind(size(C),ids(:)',1:numel(ids)))=1;
    % Orthogonalize new directions against the current design.
    if t>1
        C=C-active*(upper\(orthogonal'*Z(:,ids)));
    end
    V=Z*C;
    curv=sum(V.^2,1);
    use=curv>1e-12*norms(ids);
    if ~any(use), break; end
    ids=ids(use); C=C(:,use); V=V(:,use); curv=curv(use);
    slope=(y-Z*u)'*V;
    step=slope./curv;
    % Take a penalty-corrected step along each residual direction.
    [~,g]=penalty(u+C.*step);
    step=sign(step).*max(0,sign(step).*(slope-n*sum(C.*g,1))./curv);
    candidates=u+C.*step;
    loss=.5*mean((Z*candidates-y).^2,1);
    [value,which]=min(loss+penalty(candidates));
    if ~(value<prev), break; end
    active(ids(which),end+1)=1; %#ok<AGROW>
    [newQ,newR]=qr(Z*active,0);
    if min(abs(diag(newR)))<=sqrt(eps)*max(abs(diag(newR)))
        active(:,end)=[];
        break
    end

    orthogonal=newQ; upper=newR;
    [u,value]=optimize(active,candidates(:,which),value,orthogonal,upper);
    record(u,value,t);
    prev=value;
    % Stop after four additions without a new training score minimum.
    if k-chosen>=4, break; end
end
% First eliminate weak terms. For each restriction project in the
% loss metric and score the penalized candidates together. Only the
% selected restriction needs an additional reduced solve.
forward=k; shareTol=o.shareTol; contrasts=0;
for phase=1:2
    if phase==2
        separate=k;
        if ~ismember(o.coarseSearch,{'shared','adaptive'}) || isempty(P), break; end
        % Start with the selected independent support. Each restriction
        % in this phase ties two nonzero terms of the same feature.
        active=support; u=P(:);
        [~,upper]=qr(Z*active,0);
    end
    while size(active,2)>1 && k<budget
        p=size(active,2);
        R=upper;
        coef=(active'*u)./sum(active,1)';
        F=eye(p);
        if phase==1
            from=1:p; to=zeros(1,p);
        else
            tags=mod((0:free-1)',d)+1;
            key=(tags'*active)./sum(active,1);
            % Exclude terms compatible with zero under a local noise
            % estimate. This is a model-selection heuristic.
            sigma=norm(y-Z*u)/sqrt(n-p);
            N=R\eye(p);
            se=sigma*sqrt(sum(N.^2,2));
            strong=abs(coef)>2*se;
            agree=(key==key') & (sign(coef)==sign(coef')) & strong & strong';
            % A relative tolerance on the pre-merge estimates avoids
            % declaring two weakly resolved effects equal on fit alone.
            scale=max(abs(coef),abs(coef'));
            if k==separate && strcmp(o.coarseSearch,'adaptive')
                % Freeze one scale before any merge. For contrast a-b
                % the QR noise multiplier is norm(N(a,:)-N(b,:)).
                % The median discounts isolated discrepancies. The
                % tolerance widens below two noise units and tightens
                % above two, by at most a factor of two either way.
                [left,right]=find(triu(agree,1));
                contrasts=numel(left);
                if contrasts>=2
                    delta=abs(coef(left)-coef(right));
                    sd=sigma*sqrt(sum((N(left,:)-N(right,:)).^2,2));
                    z=median(delta./max(sd,eps(max(abs(coef)))));
                    shareTol=min(1,o.shareTol*max(.5,2/(1+(z/2)^2)));
                end
            end
            close=abs(coef-coef')<=shareTol*scale;
            [a,b]=find(triu(agree & close,1));
            if isempty(a), break; end
            from=a(:)'; to=b(:)';
            F=F(:,from)-F(:,to);
        end
        projected=R\(R'\F);
        remove=coef-projected.*((coef'*F)./sum(projected.*F,1));
        src=sub2ind(size(remove),from,1:numel(from));
        if phase==1
            remove(src)=0;
        else
            remove(src)=remove(sub2ind(size(remove),to,1:numel(to)));
        end
        trial=active*remove;
        [value,which]=min(.5*mean((Z*trial-y).^2,1)+penalty(trial));
        if to(which)>0
            active(:,to(which))=active(:,to(which))+active(:,from(which));
        end
        active(:,from(which))=[];
        [orthogonal,upper]=qr(Z*active,0);
        if min(abs(diag(upper)))<=sqrt(eps)*max(abs(diag(upper))), break; end
        [u,value]=optimize(active,trial(:,which),value,orthogonal,upper);
        record(u,value,p-1);
        if phase==2 && chosen~=k, break; end
    end
end

s=struct('selected',chosen,'objective',trace(1:k),'aicc',score(1:k), ...
    'terms',terms(1:k),'forward',forward,'separate',separate, ...
    'shareTol',shareTol,'contrasts',contrasts);

    function record(vec,obj,q)
        % Use the dimension of the proposed subspace plus the variance.
        df=q+1;
        rss=sum((Z*vec-y).^2);
        k=k+1;
        score(k)=n*log(max(rss,base)/n)+2*df*n/(n-df-1);
        trace(k)=obj; terms(k)=q;
        if score(k)<best
            best=score(k);
            P=reshape(vec,d,h);
            chosen=k; support=active;
        end
    end
    function [vec,obj]=optimize(basis,vec,obj,orth,tri)
        % Follow a penalized quadratic step on the current linear
        % subspace only if the true nonlinear objective decreases.
        for it=1:5
            [~,gradient]=penalty(vec);
            stepVec=basis*(tri\(orth'*y-n*(tri'\(basis'*gradient))));
            test=.5*mean((Z*stepVec-y).^2)+penalty(stepVec);
            if ~(test<obj), break; end
            vec=stepVec;
            if obj-test<=1e-10*max(1,obj), obj=test; break; end
            obj=test;
        end
    end
    function [v,g]=penalty(U)
        m=size(U,2);
        L=reshape(U,d,h,m);
        magnitudes=reshape(sum(abs(L).*count,2),d,m);
        if o.intercept, magnitudes(end,:)=0; end
        r=sqrt(magnitudes+o.epsilon);
        v=rowCost*sum(r-sqrt(o.epsilon),1);
        if nargout>1
            slopeR=.5*rowCost./r;
            if o.intercept, slopeR(end,:)=0; end
            H=sign(L).*count.*reshape(slopeR,d,1,m);
        end
        if ~isempty(i)
            edges=L(:,i,:)-L(:,j,:);
            e=sqrt(reshape(sum(abs(edges),1),numel(i),m)+o.epsilon);
            v=v+cost'*(e-sqrt(o.epsilon));
            if nargout>1
                J=sign(edges).*reshape(.5*cost./e,1,numel(i),m);
                for l=1:numel(i)
                    H(:,i(l),:)=H(:,i(l),:)+J(:,l,:);
                    H(:,j(l),:)=H(:,j(l),:)-J(:,l,:);
                end
            end
        end
        if nargout>1, g=reshape(H,free,m); end
    end
end
