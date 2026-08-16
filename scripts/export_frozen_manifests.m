function export_frozen_manifests(sourceFolder)
%EXPORT_FROZEN_MANIFESTS Export the reported and corrected scenario lists.
if nargin < 1
    error('Provide the folder containing the frozen study MAT files.');
end
root = fileparts(fileparts(mfilename('fullpath')));
target = fullfile(root,'data','manifests');
if ~isfolder(target), mkdir(target); end

development = load(fullfile(sourceFolder,'paper_cnn_1000.mat'),'scenarioInfo');
blind = load(fullfile(sourceFolder,'paper_blind_cnn_400.mat'),'scenarioInfo');
reportedDevelopment = load(fullfile(sourceFolder, ...
    'paper_multirate_calibrated100ms_1000.mat'),'fusionScenarioInfo');
reportedBlind = load(fullfile(sourceFolder, ...
    'paper_blind_multirate_calibrated100ms_400.mat'),'fusionScenarioInfo');

development = normalize_manifest(development.scenarioInfo,false);
blind = normalize_manifest(blind.scenarioInfo,true);
reportedDevelopment = normalize_manifest( ...
    reportedDevelopment.fusionScenarioInfo,false);
reportedBlind = normalize_manifest(reportedBlind.fusionScenarioInfo,true);

writetable(development,fullfile(target,'development_scenarios.csv'));
writetable(blind,fullfile(target,'blind_scenarios.csv'));
writetable(reportedDevelopment,fullfile(target, ...
    'reported_development_scenarios.csv'));
writetable(reportedBlind,fullfile(target,'reported_blind_scenarios.csv'));

smoke = table;
for label = unique(development.fault_class,'stable')'
    rows = find(development.fault_class == label,2,'first');
    smoke = [smoke;development(rows,:)]; %#ok<AGROW>
end
smoke.scenario_id = (1:height(smoke))';
smoke.split(:) = "test";
writetable(smoke,fullfile(target,'smoke_scenarios.csv'));
fprintf('Exported %d development, %d blind, and %d smoke scenarios.\n', ...
    height(development),height(blind),height(smoke));
fprintf('Reported fusion retained %d development and %d blind scenarios.\n', ...
    height(reportedDevelopment),height(reportedBlind));
end

function manifest = normalize_manifest(manifest,isBlind)
manifest.fault_class = string(manifest.fault_class);
if ~ismember('split',manifest.Properties.VariableNames)
    manifest.split = repmat("test",height(manifest),1);
else
    manifest.split = string(manifest.split);
end
if isBlind, manifest.split(:) = "blind"; end
keep = {'scenario_id','fault_class','rpm','torque_Nm','rds_scale', ...
    'cooling_h','coolant_C','faulted_gate','fault_time_s','split'};
manifest = manifest(:,keep);
end
