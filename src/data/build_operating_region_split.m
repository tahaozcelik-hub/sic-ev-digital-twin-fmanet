function outputFile = build_operating_region_split(datasetFile,outputFile)
%BUILD_OPERATING_REGION_SPLIT Create a class-balanced high-speed OOD split.
% Lowest 70% rpm in each class are training, next 15% validation, and the
% highest 15% are an unseen operating-region test set.
if nargin < 1, datasetFile = 'paper_multirate_calibrated_399.mat'; end
projectFolder = artifact_root();
if nargin < 2
    [~,stem] = fileparts(datasetFile);
    outputFile = [stem '_highspeed_ood.mat'];
end
source = load(fullfile(projectFolder,datasetFile));
split = strings(size(source.labels));
classNames = categories(source.labels);
for classIndex = 1:numel(classNames)
    rows = find(source.labels==classNames{classIndex});
    [~,order] = sort(source.fusionScenarioInfo.rpm(rows),'ascend');
    rows = rows(order);
    numberOfRows = numel(rows);
    trainEnd = floor(0.70*numberOfRows);
    validationEnd = floor(0.85*numberOfRows);
    split(rows(1:trainEnd)) = "train";
    split(rows(trainEnd+1:validationEnd)) = "validation";
    split(rows(validationEnd+1:end)) = "test";
end
split = categorical(split,["train","validation","test"]);
source.split = split;
save(fullfile(projectFolder,outputFile),'-struct','source','-v7.3');

splitTable = table(source.labels,split,source.fusionScenarioInfo.rpm, ...
    'VariableNames',{'fault_class','split','rpm'});
summary = groupsummary(splitTable,{'fault_class','split'}, ...
    {'min','max','mean'},'rpm');
writetable(summary,fullfile(projectFolder, ...
    replace(outputFile,'.mat','_split_summary.csv')));
fprintf('Saved high-speed OOD split: %d train, %d validation, %d test.\n', ...
    sum(split=="train"),sum(split=="validation"),sum(split=="test"));
end
