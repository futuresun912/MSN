function run_msn(dataDir,logDir,plan,names,profile)
%RUN_MSN Save one machine-readable log per dataset with benchmark_msn.
if nargin<1, dataDir='data'; end
if nargin<2, logDir='logs'; end
if nargin<3, plan='split'; end
plan=validatestring(plan,{'split','grouped'});
if nargin<5, profile='classic'; end
if nargin<4 || isempty(names)
    names={'relathe','basehock','parkinsons','sarcos','wine'};
    if strcmp(plan,'split'), names=[{'colon','pcmac'},names]; end
end
if ~isfolder(logDir), mkdir(logDir); end
for j=1:numel(names)
    name=names{j};
    dest=fullfile(logDir,[plan '-' name '.log']);
    if isfile(dest), error('MSN:Exists','Choose a new log directory.'); end
    [rows,bounds,blend]=benchmark_msn(dataDir,name,plan,1:5,profile);
    assert(size(rows,1)==5 && size(rows,2)==18);
    f=fopen(dest,'w');
    assert(f>=0,'Unable to create log.');
    cleanup=onCleanup(@()fclose(f));
    for i=1:size(rows,1)
        if ~isempty(blend)
            fprintf(f,'MSN_MIX,%s,%s',plan,name);
            fprintf(f,',%.17g',blend(i,:)); fprintf(f,'\n');
        end
        if isfinite(bounds(i,1))
            fprintf(f,'MSN_BOUND,%s,%s,%.0f',plan,name,rows(i,1));
            fprintf(f,',%.17g',bounds(i,:));
            fprintf(f,'\n');
        end
        fprintf(f,'MSN_ROW,%s,%s',plan,name);
        fprintf(f,',%.17g',rows(i,:));
        fprintf(f,'\n');
    end
    clear cleanup
end
end
