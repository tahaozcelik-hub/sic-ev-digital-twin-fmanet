function report = validate_cnn_dataset(datasetFile,expectedScenarios)
%VALIDATE_CNN_DATASET Check dimensions, balance, leakage, and finite values.
if nargin < 1, datasetFile = 'paper_cnn_400.mat'; end
if nargin < 2, expectedScenarios = 400; end
projectFolder = artifact_root();
datasetFile = fullfile(projectFolder,datasetFile);
if ~isfile(datasetFile), error('Dataset not found: %s',datasetFile); end
s = load(datasetFile,'X','windowInfo','scenarioInfo','channelNames','configuration');

dimensions = size(s.X);
checks = strings(0,1);
passed = true(0,1);
[checks,passed] = addCheck(checks,passed,"13 channels",dimensions(1)==13);
[checks,passed] = addCheck(checks,passed,"Window count matches metadata", ...
    dimensions(3)==height(s.windowInfo));
[checks,passed] = addCheck(checks,passed,"Scenario count matches requested run", ...
    height(s.scenarioInfo)==expectedScenarios);
[checks,passed] = addCheck(checks,passed,"No NaN/Inf",all(isfinite(s.X),'all'));
[checks,passed] = addCheck(checks,passed,"Window length matches configuration", ...
    dimensions(2)==s.configuration.windowSamples);
[checks,passed] = addCheck(checks,passed,"All four classes present", ...
    numel(unique(s.scenarioInfo.fault_class))==4);

scenarioSplitCounts = groupsummary(s.windowInfo,'scenario_id', ...
    @(x) numel(unique(x)),'split');
noLeakage = all(scenarioSplitCounts.fun1_split==1);
[checks,passed] = addCheck(checks,passed, ...
    "No scenario appears in multiple splits",noLeakage);

report = table(checks,passed,'VariableNames',{'check','passed'});
disp(report);
disp(groupsummary(s.scenarioInfo,{'fault_class','split'}));
fprintf('X size: %s | scenarios: %d | windows: %d\n', ...
    mat2str(dimensions),height(s.scenarioInfo),height(s.windowInfo));
fprintf('Channels:\n  %s\n',strjoin(s.channelNames,sprintf('\n  ')));
if ~all(passed)
    error('Dataset validation failed. Do not train until failed checks are fixed.');
end
end

function [names,values] = addCheck(names,values,name,value)
names(end+1,1) = name;
values(end+1,1) = value;
end
