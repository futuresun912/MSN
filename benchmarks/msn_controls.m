function rows=msn_controls(dataDir,name,columns,outputFile)
%MSN_CONTROLS Fixed-design comparisons for Sections 7.2.5 to 7.2.7.
% Same ridge initialization and input representation for every loss variant.
% No selection. Test scores and reference figures never enter fitting.
if nargin<3, columns=1:5; end
if nargin<4, outputFile=''; end
tasks={'colon','relathe','pcmac','basehock','parkinsons','sarcos','wine'};
name=validatestring(name,tasks);
if strcmp(name,'colon'), family='small';
elseif any(strcmp(name,tasks(2:4))), family='text';
else, family='regression'; end
grid=msn_grid(family);
base=grid{1};
base.sparseTheta=strcmp(family,'text');
D=load(fullfile(dataDir,[name '.mat']),'X','y');
S=load(fullfile(dataDir,['split_' name '.mat']),'train','test','seeds');
validateattributes(columns,{'numeric'},{'vector','integer','positive','<=',numel(S.seeds)});
assert(numel(unique(columns))==numel(columns));
names={'ridge','msn22','rows_only','edges_only','fix_edges','fix_rows','fix_both',...
       'msn11','msn12','msn21'};
fields={'seed','score1','score2','screened','active_rows','zeros_in_active', ...
        'near_edges','edge_count','iterations','stable','objective0','objective'};
if ~isempty(outputFile)
    if isfile(outputFile), error('MSN:Exists','Choose a new output file.'); end
    f=fopen(outputFile,'w');
    assert(f>=0);
    cleanup=onCleanup(@()fclose(f)); %#ok<NASGU>
    fprintf(f,'dataset,variant,%s\n',strjoin(fields,','));
end
rows=cell(numel(columns)*numel(names),2+numel(fields));
r=0;
for c=reshape(columns,1,[])
    tr=S.train(:,c); te=S.test(:,c);
    assert(isempty(intersect(tr,te)));
    [fullFit,warm]=msn_fit(D.X(tr,:),D.y(tr),base);
    for j=1:numel(names)
        o=base;
        switch names{j}
            case 'ridge', m=warm;
            case 'msn22', m=fullFit;
            case 'rows_only', o.mu=0;
            case 'edges_only', o.mu=1;
            case 'fix_edges', o.fixedAlpha='edges';
            case 'fix_rows', o.fixedAlpha='rows';
            case 'fix_both', o.fixedAlpha='both';
            case 'msn11', o.k=1; o.p=1;
            case 'msn12', o.k=1;
            case 'msn21', o.p=1;
        end
        if j>2, m=msn_fit(D.X(tr,:),D.y(tr),o); end
        assert(isequal(m.transform.columns,warm.transform.columns));
        [~,score]=msn_predict(m,D.X(te,:));
        metrics=msn_metrics(D.y(te),score,base.task);
        active=nnz(any(m.Theta,2));
        localZeros=active*size(m.Theta,2)-nnz(m.Theta);
        diagnostics=[0 0 0 0 NaN NaN];
        if j>1
            a=m.info;
            near=nnz(a.edgeNorms<=.1*mean(a.edgeNorms));
            diagnostics=[near a.edgeCount a.iterations a.objectiveStable a.objective([1 end])'];
        end
        vals=[S.seeds(c) metrics numel(m.transform.columns) active localZeros diagnostics];
        assert(all(isfinite(vals(1:10))) && (j==1 || all(isfinite(vals))));
        r=r+1;
        rows(r,:)=[{name names{j}},num2cell(vals)];
        if ~isempty(outputFile)
            fprintf(f,'%s,%s',name,names{j});
            fprintf(f,',%.17g',vals);
            fprintf(f,'\n');
        end
    end
end
end
