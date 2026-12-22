function [rows, first, names] = msn_synthetic(seeds, outputFile, warmStart)
%MSN_SYNTHETIC Reconstruct the Section 7.1 study and audit sparse structure.
%   [rows,first,names] = msn_synthetic([1 23 347 811 1559],'synthetic.csv')
%   returns one numeric row per seed and variant. first contains the first
%   training problem, true coefficients and both estimates for inspection.
%   Omit outputFile for an in-memory run. No additional toolboxes are used.
%   The third argument accepts 'ridge' or 'components' for a comparison of
%   warm starts. Do not select one based on the test or recovery results.
%
%   Fig. 3 shows MSN11 and normalized errors relative to other methods.
%   Its random draws, link mask and normalization constants are unavailable.
%   We report raw errors, also run MSN22 and add an independent test set.
%   Only training graph links are supplied. New samples are predicted from
%   features alone. With iid Gaussian covariates the latent group cannot be
%   inferred from a new row. The population floor below illustrates this.
if nargin < 1, seeds = [1 23 347 811 1559]; end
if nargin < 2, outputFile = ''; end
if nargin < 3, warmStart = 'ridge'; end
warmStart = validatestring(warmStart,{'ridge','components'});
validateattributes(seeds,{'numeric'},{'vector','integer','nonempty','>=',0,'<',2^32});
assert(numel(unique(seeds)) == numel(seeds),'Use distinct seeds.');
if ~isempty(outputFile) && isfile(outputFile)
    error('MSN:Exists','Choose a new output file.');
end
state = rng;
cleanup = onCleanup(@() rng(state)); %#ok<NASGU>
names = {'seed','k','p','lambda1','lambda2','mu','validation_rmse', ...
    'validation_mae','test_rmse','test_mae','population_rmse_floor', ...
    'row_f1','entry_f1','cluster_f1','shared_f1','relative_theta_error', ...
    'row_sparsity','entry_sparsity','exact_zero_fraction','selected_iterations', ...
    'selected_converged','grid_converged','grid_size','component_start'};
rows = zeros(2*numel(seeds),numel(names));
first = struct();
r = 0;
for i = 1:numel(seeds)
    [X,y,group,V,v,T,t,truth,edges,weights]=msn_draw(seeds(i));
    if i==1
        first = struct('X',X,'y',y,'group',group,'edges',edges,'truth',truth);
    end
    % Conditional on the three weight vectors, the expected squared
    % error of the optimal feature-only predictor has this square root.
    centered = bsxfun(@minus,weights,mean(weights,2));
    floorRMSE = sqrt(.01+mean(sum(centered.^2,1)));
    for k = [1 2]
        opts = struct('task','regression','start',warmStart,'standardize',false,'intercept',false, ...
            'edges',edges,'neighbors',10,'k',k,'p',k,'tol',1e-4,'maxIter',500);
        best = inf;
        solved = 0;
        attempted = 0;
        for lambda = [1e-4 1e-3 1e-2 1e-1 1]
            opts.lambda1 = lambda;
            opts.lambda2 = lambda;
            for mu = [.2 .5 .8]
                opts.mu = mu;
                fit = msn_fit(X,y,opts);
                assert(fit.info.edgeCount==size(edges,1));
                solved = solved + fit.info.converged;
                attempted = attempted + 1;
                e = errors(msn_predict(fit,V),v);
                if e(1) < best
                    selected = fit;
                    choice = [lambda lambda mu e];
                    best = e(1);
                end
            end
        end
        testError = errors(msn_predict(selected,T),t);
        W = selected.Theta;
        assert(isequal(size(W),size(truth)) && all(isfinite(W(:))));
        diagnostics = msn_recovery_scores(W,truth,group,edges);
        r = r+1;
        rows(r,:) = [double(seeds(i)) k k choice testError floorRMSE diagnostics ...
            selected.info.iterations selected.info.converged solved attempted strcmp(warmStart,'components')];
        if i==1, first.(sprintf('Theta%d%d',k,k)) = W; end
    end
end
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
