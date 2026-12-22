function run_msn(dataDir,logDir,plan,names)
%RUN_MSN Save one machine-readable log per dataset with benchmark_msn.
if nargin<1, dataDir='data'; end
if nargin<2, logDir='logs'; end
if nargin<3, plan='split'; end
plan=validatestring(plan,{'split','grouped'});
if nargin<4
    names={'relathe','basehock','parkinsons','sarcos','wine'};
    if strcmp(plan,'split'), names=[{'colon','pcmac'},names]; end
end
if ~isfolder(logDir), mkdir(logDir); end
for j=1:numel(names)
    name=names{j};
    dest=fullfile(logDir,[plan '-' name '.log']);
    if isfile(dest), error('MSN:Exists','Choose a new log directory.'); end
    rows=benchmark_msn(dataDir,name,plan);
    assert(size(rows,1)==5 && size(rows,2)==18);
    f=fopen(dest,'w');
    assert(f>=0,'Unable to create log.');
    cleanup=onCleanup(@()fclose(f));
    for i=1:size(rows,1)
        fprintf(f,'MSN_ROW,%s,%s',plan,name);
        fprintf(f,',%.17g',rows(i,:));
        fprintf(f,'\n');
    end
    clear cleanup
end
end
