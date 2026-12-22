function test_adaptive_sharing()
% Explicit orthogonal design with two blocks and one opposing effect.
r=(0:15)';
B=(-1).^floor(r./[1 2 4 8]);
X=repmat(B(:,1:3),2,1);
g=[ones(16,1);2*ones(16,1)];
[i,j]=find(triu(g==g',1));
o=struct('k',1,'p',1,'lambda1',1e-5,'lambda2',1e-5,'coarseIter',90, ...
    'start','zero','standardize',false,'intercept',false,'maxIter',10, ...
    'edges',[i j],'coarseSearch','adaptive');
noise=.12*[B(:,4);B(:,4)];
for factor=[1 1.25]
    y=[B(:,1:3)*[1;2;-3];B(:,1:3)*[factor;2*factor;3]]+noise;
    m=msn_fit(X,y,o);
    q=m.info.coarse.pursuit;
    assert(m.info.coarse.accepted && q.contrasts==2);
    assert(m.Theta(3,1)*m.Theta(3,end)<0);
    if factor==1
        assert(q.shareTol>.1 && q.shareTol<=.2 && q.selected>q.separate);
        assert(all(m.Theta(1:2,1)==m.Theta(1:2,end)));
    else
        assert(q.shareTol<.1 && q.shareTol>=.05 && q.selected<=q.separate);
        assert(all(m.Theta(1:2,1)~=m.Theta(1:2,end)));
    end
    % Freezing the reported tolerance must recover the same trajectory.
    fixed=o; fixed.coarseSearch='shared'; fixed.shareTol=q.shareTol;
    ref=msn_fit(X,y,fixed);
    assert(isequal(ref.Theta,m.Theta));
end
% A single eligible contrast cannot establish a pooled scale.
o.shareTol=.07;
y=[B(:,1:3)*[1;2;-3];B(:,1:3)*[1;-2;3]]+noise;
lone=msn_fit(X,y,o);
q=lone.info.coarse.pursuit;
assert(q.contrasts==1 && q.shareTol==o.shareTol);
end
