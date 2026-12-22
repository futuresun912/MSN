function msn_divide(dataDir,file,columns)
%MSN_DIVIDE Matched Parkinsons and Sarcos experiments for Figs. 8 and 9.
% Run from the checkout after addpath('benchmarks') and data preparation.
% Pass a new CSV path. Select split columns only for smaller smoke tests.
if nargin<1, dataDir='data'; end
if nargin<2, file='divide.csv'; end
if nargin<3, columns=1:5; end
validateattributes(columns,{'numeric'},{'integer','vector','positive','<=',5});
assert(numel(unique(columns))==numel(columns),'Duplicate split.');
if exist(file,'file'), error('MSN:Output','Use a new CSV path.'); end
fid=fopen(file,'w');
if fid<0, error('MSN:Output','Cannot create the CSV.'); end
cleanup=onCleanup(@()fclose(fid));
fprintf(fid,['dataset,seed,n,h,rmse,mae,local_rmse,local_mae,fit_s,predict_s,' ...
    'client_cpu_s,worker_limit,converged_parts,max_iterations,smallest_group,largest_group\n']);
o=struct('k',2,'p',2,'neighbors',10,'lambda1',1e-3,'lambda2',1e-3, ...
    'mu',.5,'start','ridge','tol',1e-4,'maxIter',500);
% Warm up on unrelated data before timing either branch.
Z=reshape(sin(1:960),80,12);
for h=[1 4]
    o.partitions=h;
    msn_predict(msn_fit(Z,Z(:,1),o),Z(1:5,:));
end
for name={'parkinsons','sarcos'}
    d=load(fullfile(dataDir,[name{1} '.mat']),'X','y');
    s=load(fullfile(dataDir,['split_' name{1} '.mat']));
    for c=reshape(columns,1,[])
        ids=[s.train(:,c);s.valid(:,c);s.test(:,c)];
        assert(numel(unique(ids))==numel(ids) && all(ids>=1 & ids<=size(d.X,1)));
        test=s.test(:,c);
        Q=d.X(test,:); target=d.y(test);
        for n=200:200:1200
            % Use nested prefixes of the shuffled training rows, keeping
            % the test set fixed. The H sweep reuses H=4 at n=1200.
            tr=s.train(1:n,c);
            X=d.X(tr,:); y=d.y(tr);
            hs=[1 4];
            if n==1200, hs=[1 4 2 6 8 10]; end
            if mod(c+n/200,2)==1, hs=fliplr(hs); end
            for h=hs
                o.partitions=h;
                cpu=cputime; start=tic;
                m=msn_fit(X,y,o);
                fit=toc(start); clientCPU=cputime-cpu;
                start=tic;
                pred=msn_predict(m,Q);
                predict=toc(start);
                score=msn_metrics(target,pred,'regression');
                if h>1
                    % Same local coefficients with the global correction disabled.
                    m.globalW(:)=0;
                    local=msn_metrics(target,msn_predict(m,Q),'regression');
                    parts=m.info.parts;
                    count=accumarray(m.info.partition,1,[h 1]);
                    workers=m.info.workerLimit;
                else
                    local=score;
                    parts={m.info}; count=n; workers=0;
                end
                assert(min(count)>0 && sum(count)==n);
                ok=sum(cellfun(@(x)x.converged,parts));
                steps=max(cellfun(@(x)x.iterations,parts));
                out=[s.seeds(c),n,h,score,local,fit,predict,clientCPU,workers,ok,steps,min(count),max(count)];
                assert(all(isfinite(out)));
                fprintf(fid,'%s',name{1}); fprintf(fid,',%.17g',out); fprintf(fid,'\n');
            end
        end
        fprintf('MSN divide completed %s, seed %d\n',name{1},s.seeds(c));
    end
end
end
