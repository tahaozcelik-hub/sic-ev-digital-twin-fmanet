function outputFolder = run_reproduction(bundleFolder)
%RUN_REPRODUCTION Recompute the reported blind metrics from frozen assets.
startup;
if nargin < 1
    bundleFolder = fullfile(project_root(),'dist', ...
        'sicev_fmanet_reproduction_v1');
end
verify_release(bundleFolder);
outputFolder = begin_run('reported_reproduction');
stage_reproduction_assets(bundleFolder,outputFolder);
evaluate_blind_fmanet_study( ...
    'paper_multirate_calibrated100ms_1000.mat', ...
    'paper_blind_multirate_calibrated100ms_400.mat', ...
    [26000 26001 26002]);
fprintf('Reported blind evaluation reproduced in %s.\n',outputFolder);
end
