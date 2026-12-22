function o=msn_options(opts)
o=struct('task','regression','k',2,'p',2,'lambda1',1e-3,'lambda2',1e-3, ...
    'mu',.5,'neighbors',10,'standardize',true,'intercept',true, ...
    'maxIter',500,'minIter',5,'tol',1e-4,'epsilon',1e-6,'reweightEvery',10, ...
    'ridge',1,'start','ridge','edges',[],'map','linear','maxFeatures',Inf, ...
    'localSize',48,'localBudget',Inf,'bandwidth',1,'weberTol',1e-6,'weberIter',100,'partitions',1,'anchor',0,'gapTol',1e-4,'support',[], ...
    'fixedAlpha','none','sparseTheta',false,'accelerate',false,'consensus',false, ...
    'coarseIter',0,'coarseGraph','triangles','lambdaGrid',[],'coarseSearch','standard','shareTol',.1);
if ~isstruct(opts) || ~isscalar(opts), error('MSN:Option','Options must be one struct.'); end
names=fieldnames(opts);
for i=1:numel(names)
    key=names{i};
    if ~isfield(o,key), error('MSN:Option','Unknown option %s.',key); end
    o.(key)=opts.(key);
end
o.task=validatestring(o.task,{'classification','regression'});
o.coarseGraph=validatestring(o.coarseGraph,{'triangles','diffusion'});
o.coarseSearch=validatestring(o.coarseSearch,{'standard','joint','shared','independent','adaptive','feature'});
o.map=validatestring(o.map,{'linear','tfidf','logcount','binary','logscale'});
o.start=validatestring(o.start,{'ridge','local','tangent','components','pooled','zero'});
for v={'neighbors','maxIter','minIter','weberIter','localSize','partitions','reweightEvery'}
    validateattributes(o.(v{1}),{'numeric'},{'scalar','real','finite','integer','positive'});
end
for v={'epsilon','lambda1','lambda2','ridge','bandwidth','weberTol'}
    validateattributes(o.(v{1}),{'numeric'},{'scalar','real','finite','positive'});
end
for v={'standardize','intercept','sparseTheta','accelerate','consensus'}
    validateattributes(o.(v{1}),{'numeric','logical'},{'scalar','binary'});
    o.(v{1})=logical(o.(v{1}));
end
validateattributes(o.mu,{'numeric'},{'real','scalar','>=',0,'<=',1});
validateattributes(o.anchor,{'numeric'},{'real','finite','scalar','nonnegative'});
validateattributes(o.gapTol,{'numeric'},{'real','finite','scalar','nonnegative'});
if o.anchor>0 && ~(o.k==2 && o.p==2)
    error('MSN:Anchor','The anchored objective requires MSN22.');
end
validateattributes(o.shareTol,{'numeric'},{'real','finite','scalar','>=',0,'<=',1});
validateattributes(o.coarseIter,{'numeric'},{'real','finite','scalar','nonnegative','integer'});
if o.coarseIter>0 && ~(o.k==1 && o.p==1 && strcmp(o.task,'regression') && ...
        o.partitions==1 && o.mu>0)
    error('MSN:Coarse','Use graph regression with k=p=1, mu>0 and a single partition.');
end
if ~strcmp(o.coarseSearch,'standard') && o.coarseIter==0
    error('MSN:Search','A positive coarseIter budget is required for this search.');
end
validateattributes(o.localBudget,{'numeric'},{'real','scalar','positive'});
if isfinite(o.localBudget)
    if fix(o.localBudget)~=o.localBudget || ~strcmp(o.task,'regression') || ...
            o.anchor==0 || ~o.intercept || o.partitions~=1 || strcmp(o.start,'zero')
        error('MSN:Budget','Use an integer budget and anchored single-partition regression with an intercept and a nonzero initializer.');
    end
    o.localBudget=double(o.localBudget);
end
if ~isempty(o.lambdaGrid)
    validateattributes(o.lambdaGrid,{'numeric'},{'real','finite','positive','vector'});
    if o.k~=1 || o.p~=1 || ~strcmp(o.task,'regression') || o.partitions~=1
        error('MSN:Path','lambdaGrid requires single-partition MSN11 regression.');
    end
    o.lambdaGrid=unique(full(double(o.lambdaGrid(:)')),'stable');
end
o.fixedAlpha=validatestring(o.fixedAlpha,{'none','edges','rows','both'});
if ~strcmp(o.fixedAlpha,'none') && (o.anchor~=0 || o.k~=2 || o.p~=2)
    error('MSN:FixedAlpha','Scale ablations require unanchored MSN22.');
end
if o.consensus && (o.k~=2 || o.p~=2 || o.anchor~=0 || o.mu<=0 || o.mu>=1 || ...
        o.partitions~=1 || ~strcmp(o.fixedAlpha,'none') || ...
        ~isempty(o.support) || isfinite(o.maxFeatures))
    error('MSN:Consensus','Use full-width, unanchored MSN22, one partition and 0 < mu < 1.');
end
validateattributes(o.tol,{'numeric'},{'real','finite','scalar','nonnegative'});
validateattributes(o.maxFeatures,{'numeric'},{'real','scalar','positive'});
if (isfinite(o.maxFeatures) && fix(o.maxFeatures)~=o.maxFeatures) || ...
        ~isscalar(o.p) || ~isscalar(o.k) || ~ismember(o.p,[1,2]) || ~ismember(o.k,[1,2])
    error('MSN:Option','Use positive integer feature limits and k,p in {1,2}.');
end
end
