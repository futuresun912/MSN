function grid=msn_grid(group)
%MSN_GRID Fixed compact grids shared within each problem family.
% Tune one joint validation criterion. The reference scores are never read.
base=struct('neighbors',10,'k',2,'p',2,'tol',1e-4,'task','classification');
switch group
    case 'small'
        % No published validation set for Colon. Use one fixed preset.
        base.maxFeatures=128;
        base.ridge=10;
        grid={config(base,'ridge','linear',.1,1e-4,500,10,1)};
    case 'text'
        grid=cell(1,2);
        base.maxFeatures=512;
        grid{1}=config(base,'ridge','tfidf',.1,1e-4,24,1,1);
        base.maxFeatures=384;
        grid{2}=config(base,'ridge','tfidf',.1,1e-3,24,1,1);
    case 'regression'
        base.task='regression';
        grid={config(base,'ridge','linear',.3,1e-4,200,1,1), ...
              config(base,'local','linear',.3,1e-4,100,1,.5), ...
              config(base,'tangent','linear',.3,1e-4,40,.03,1.4), ...
              config(base,'tangent','linear',.3,1e-4,40,.003,2), ...
              config(base,'tangent','linear',.3,1e-4,40,.3,.7), ...
              config(base,'tangent','logscale',.3,1e-4,40,.3,.7), ...
              config(base,'tangent','logscale',.3,1e-4,40,.03,1.4), ...
              config(base,'tangent','logscale',.3,1e-4,40,.3,1.4)};
    otherwise
        error('MSN:Grid','Unknown task family.');
end
end
function o=config(o,start,map,mu,lambda,budget,ridge,h)
o.start=start; o.map=map;
o.lambda1=lambda; o.lambda2=lambda; o.mu=mu;
o.maxIter=budget; o.ridge=ridge; o.bandwidth=h;
end
