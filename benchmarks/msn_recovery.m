function [rows,first,names]=msn_recovery(seeds,outputFile)
%MSN_RECOVERY Compare two initializers before and after unrestricted MSN11.
% The first five seeds repeat the exploratory Section 7.1 reconstruction.
% Run msn_recovery(10001:10020,'recovery_repeat.csv') for fresh draws.
% Fixed solver settings, no validation/test labels or truth in fitting.
if nargin<1, seeds=[1 23 347 811 1559]; end
if nargin<2, outputFile=''; end
validateattributes(seeds,{'numeric'},{'vector','integer','nonempty','>=',0,'<',2^32});
assert(numel(unique(seeds))==numel(seeds),'Use distinct seeds.');
if ~isempty(outputFile) && isfile(outputFile)
    error('MSN:Exists','Choose a new output file.');
end
state=rng;
cleanup=onCleanup(@()rng(state)); %#ok<NASGU>
names={'seed','pooled','optimized','validation_rmse','validation_mae', ...
    'test_rmse','test_mae','row_f1','entry_f1','cluster_f1','shared_f1', ...
    'relative_theta_error','row_sparsity','entry_sparsity','exact_zero_fraction', ...
    'objective','iterations','converged','components'};
rows=zeros(4*numel(seeds),numel(names));
r=0;
first=struct();
for i=1:numel(seeds)
    [X,y,group,V,v,T,t,truth,edges]=msn_draw(seeds(i));
    A=sparse(edges(:,1),edges(:,2),1,45,45);
    [~,~,cuts]=dmperm(A+A'+speye(45));
    if i==1
        first=struct('X',X,'y',y,'group',group,'edges',edges,'truth',truth);
    end
    o=struct('edges',edges,'standardize',false,'intercept',false, ...
        'neighbors',10,'k',1,'p',1,'lambda1',1e-4,'lambda2',1e-4, ...
        'mu',.5,'tol',1e-4,'maxIter',500);
    for start={'components','pooled'}
        o.start=start{1};
        [fit,warm]=msn_fit(X,y,o);
        assert(fit.info.edgeCount==189);
        for optimized=0:1
            if optimized
                m=fit;
                info=[fit.info.objective(end),fit.info.iterations,fit.info.converged];
            else
                m=warm;
                info=[fit.info.objective(1),0,0];
            end
            r=r+1;
            rows(r,:)=[double(seeds(i)),strcmp(o.start,'pooled'),optimized, ...
                errors(msn_predict(m,V),v),errors(msn_predict(m,T),t), ...
                msn_recovery_scores(m.Theta,truth,group,edges),info,numel(cuts)-1];
            if i==1, first.(sprintf('%s%d',o.start,optimized))=m.Theta; end
        end
    end
end
assert(all(isfinite(rows(:))));
if ~isempty(outputFile)
    file = fopen(outputFile,'w');
    assert(file>=0,'Cannot create the synthetic results file.');
    closeFile = onCleanup(@() fclose(file)); %#ok<NASGU>
    fprintf(file,'%s\n',strjoin(names,','));
    fprintf(file,[repmat('%.17g,',1,numel(names)-1) '%.17g\n'],rows');
end
end

function e = errors(pred,target)
assert(isvector(pred) && numel(pred)==numel(target) && all(isfinite(pred(:))));
d = pred(:)-target;
e = [sqrt(mean(d.^2)) mean(abs(d))];
end
