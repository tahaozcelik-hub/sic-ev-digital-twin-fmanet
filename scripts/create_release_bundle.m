function manifest = create_release_bundle(sourceFolder,targetFolder)
%CREATE_RELEASE_BUNDLE Package the frozen datasets and trained ensembles.
if nargin < 2
    targetFolder = fullfile(project_root(),'dist', ...
        'sicev_fmanet_reproduction_v1');
end
groups = {
    'data/development',{'paper_classical_1000.csv', ...
        'paper_classical_1000.mat','paper_cnn_1000.mat', ...
        'paper_multirate_calibrated100ms_1000.mat'};
    'data/blind',{'paper_blind_classical_400.csv', ...
        'paper_blind_classical_400.mat','paper_blind_cnn_400.mat', ...
        'paper_blind_multirate_calibrated100ms_400.mat'};
    'data/calibration',{'paper_thermal_calibration.mat'};
    'models',{
        'paper_multirate_calibrated100ms_1000_fmanet_diagnostic_v_seed26000_model.mat', ...
        'paper_multirate_calibrated100ms_1000_fmanet_diagnostic_v_seed26001_model.mat', ...
        'paper_multirate_calibrated100ms_1000_fmanet_diagnostic_v_seed26002_model.mat', ...
        'paper_multirate_calibrated100ms_1000_fusion_seed14900_model.mat', ...
        'paper_multirate_calibrated100ms_1000_fusion_seed14901_model.mat', ...
        'paper_multirate_calibrated100ms_1000_fusion_seed14902_model.mat'};
    'validation',{'paper_blind_multirate_calibrated100ms_400_frozen_evaluation.mat', ...
        'paper_thermal_long_horizon_validation_1000.mat'}};
paths = strings(0,1); bytes = zeros(0,1); hashes = strings(0,1);
for group = 1:size(groups,1)
    destination = fullfile(targetFolder,groups{group,1});
    if ~isfolder(destination), mkdir(destination); end
    names = groups{group,2};
    for index = 1:numel(names)
        source = fullfile(sourceFolder,names{index});
        if ~isfile(source), error('Missing release input: %s',source); end
        target = fullfile(destination,names{index});
        copyfile(source,target);
        details = dir(target);
        paths(end+1,1) = replace(string(target), ...
            string(targetFolder)+filesep,""); %#ok<AGROW>
        paths(end) = replace(paths(end),filesep,'/');
        bytes(end+1,1) = details.bytes; %#ok<AGROW>
        hashes(end+1,1) = sha256_file(target); %#ok<AGROW>
    end
end
supportFiles = {
    fullfile(project_root(),'data','ARCHIVE_README.md'),'README.md';
    fullfile(project_root(),'data','DATA_LICENSE.md'),'LICENSE_DATA.md'};
for index = 1:size(supportFiles,1)
    target = fullfile(targetFolder,supportFiles{index,2});
    copyfile(supportFiles{index,1},target);
    details = dir(target);
    paths(end+1,1) = string(supportFiles{index,2}); %#ok<AGROW>
    bytes(end+1,1) = details.bytes; %#ok<AGROW>
    hashes(end+1,1) = sha256_file(target); %#ok<AGROW>
end
manifest = table(paths,bytes,hashes, ...
    'VariableNames',{'path','bytes','sha256'});
manifest = sortrows(manifest,'path');
writetable(manifest,fullfile(targetFolder,'release_manifest.csv'));
end
