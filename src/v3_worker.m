function v3_worker(workerIndex,numWorkers,sets)
%V3_WORKER Simulate the manifest rows assigned to one worker process.
% Rows are assigned by position within the selected sets (round robin);
% finished scenarios are skipped, so the run can be resumed at any time.
here = fileparts(mfilename('fullpath')); root = fileparts(here);
addpath(here,fullfile(root,'model')); cd(fullfile(root,'model'));
evalin('base','v3_params');
load(fullfile(root,'data','manifest_v3.mat'),'M');
sel = find(ismember(M.set,string(sets)));
% development and blind scenarios first, in a fixed random order, so that
% class-balanced subsets are available early; then the remaining sets
core = sel(ismember(M.set(sel),["dev","blind"]));
core = core(randperm(RandStream('mt19937ar','Seed',1),numel(core)));
sel = [sel(M.set(sel)=="pilot"); core; sel(~ismember(M.set(sel),["pilot","dev","blind"]))];
sel = sel(workerIndex:numWorkers:end);
logFile = fullfile(root,'logs',sprintf('worker_%02d.log',workerIndex));
for k = 1:numel(sel)
    row = M(sel(k),:);
    folder = fullfile(root,'data','raw',char(row.set));
    if ~isfolder(folder), mkdir(folder); end
    file = fullfile(folder,sprintf('s%05d.mat',row.id));
    if isfile(file), continue; end
    for attempt = 1:2
        try
            rec = v3_run_scenario(v3_scenario_from_row(row));
            rec.meta.row = table2struct(row);
            tmp = [file '.tmp'];
            save(tmp,'-struct','rec','-v7'); movefile(tmp,file,'f');
            note(logFile,sprintf('%s id %d (%s/%s) ok %.0f s Tjmax %.1f trip %d losserr %.2f%%', ...
                char(datetime('now','Format','HH:mm:ss')),row.id,row.set,row.label, ...
                rec.meta.wall_s,rec.meta.tj_max_C,rec.meta.tripped,rec.meta.loss_tot_err_pct));
            break;
        catch err
            note(logFile,sprintf('%s id %d attempt %d FAILED: %s', ...
                char(datetime('now','Format','HH:mm:ss')),row.id,attempt,strrep(err.message,newline,' ')));
        end
    end
end
note(logFile,sprintf('%s worker %d finished',char(datetime('now','Format','HH:mm:ss')),workerIndex));
end

function note(file,text)
fid = fopen(file,'a'); fprintf(fid,'%s\n',text); fclose(fid);
end
