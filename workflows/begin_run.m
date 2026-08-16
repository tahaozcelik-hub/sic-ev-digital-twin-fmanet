function folder = begin_run(runName)
%BEGIN_RUN Create an isolated artifact folder and make it active.
if nargin < 1, runName = 'run'; end
timestamp = string(datetime('now','Format','yyyyMMdd_HHmmss'));
folder = fullfile(project_root(),'artifacts', ...
    char(string(runName) + "_" + timestamp));
mkdir(folder);
setenv('SICEV_ARTIFACT_ROOT',folder);
fprintf('Artifacts: %s\n',folder);
end
