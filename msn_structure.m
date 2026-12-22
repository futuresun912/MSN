function s=msn_structure(m,edgeIds)
%MSN_STRUCTURE Inspect fitted rows, sample-specific support and edge scales.
% s=msn_structure(m) returns row factors, edge scales and sparsity counts.
% s=msn_structure(m,ids) also returns factors for selected graph differences.
% Model coordinates are transformed. The optional last edge row is the bias.
% Scales minimize each group term of Eq. (19) separately. For k*p/(k+p)<1
% these describe the unsmoothed penalty, not the solver's finite slope.
% Do not assume a single beta matrix meets all constraints of Eq. (8).
if ~isfield(m.info,'edges') || ~isfield(m.info,'rowNorms')
    error('MSN:Structure','Use a fitted, single-partition model with edge metadata.');
end
if nargin<2, edgeIds=[]; end
a=m.info; o=m.options;
if ~isempty(edgeIds)
    validateattributes(edgeIds,{'numeric'},{'vector','integer','positive','<=',a.edgeCount});
end
idx=m.transform.columns;
T=m.Theta;
d=size(T,1);
n=size(T,2);
s.columns=idx;
s.excluded=d-numel(idx);
s.active=full(any(T,2));
s.zeroRows=numel(idx)-nnz(s.active);
s.zeroEntriesInActive=nnz(s.active)*n-nnz(T);
s.nonzeroBySample=full(sum(T~=0,1));
s.edges=a.edges;
s.multiplicity=a.multiplicity;
s.fused=(a.edgeNorms==0);
s.rowScale=zeros(d,1);
s.rowScale(idx)=scale(a.rowNorms,o,{'rows','both'});
s.edgeScale=scale(a.edgeNorms,o,{'edges','both'});
den=s.rowScale;
den(den==0)=1;
s.rowBeta=spdiags(1./den,0,d,d)*T;
s.edgeIds=reshape(edgeIds,1,[]);
if ~isempty(edgeIds)
    e=a.edges(edgeIds,:);
    D=T(:,e(:,1))-T(:,e(:,2));
    if o.intercept, D=[D;(m.bias(e(:,1))-m.bias(e(:,2)))']; end
    div=s.edgeScale(s.edgeIds);
    div(div==0)=1;
    s.edgeBeta=bsxfun(@rdivide,D,div);
end
end

function value=scale(t,o,kinds)
if any(strcmp(o.fixedAlpha,kinds))
    value=ones(size(t));
else
    value=(o.p*o.lambda2/(o.k*o.lambda1))^(1/(o.k+o.p))*t.^(o.p/(o.k+o.p));
end
end
