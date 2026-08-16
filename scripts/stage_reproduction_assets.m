function stage_reproduction_assets(bundleFolder,targetFolder)
%STAGE_REPRODUCTION_ASSETS Copy frozen evaluation inputs into one run.
development = 'paper_multirate_calibrated100ms_1000.mat';
blind = 'paper_blind_multirate_calibrated100ms_400.mat';
copyfile(fullfile(bundleFolder,'data','development',development), ...
    fullfile(targetFolder,development));
copyfile(fullfile(bundleFolder,'data','blind',blind), ...
    fullfile(targetFolder,blind));
modelFiles = dir(fullfile(bundleFolder,'models','*.mat'));
for index = 1:numel(modelFiles)
    copyfile(fullfile(modelFiles(index).folder,modelFiles(index).name), ...
        fullfile(targetFolder,modelFiles(index).name));
end
end
