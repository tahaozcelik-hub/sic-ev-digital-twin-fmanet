function summary = run_multirate_ablation_study(datasetFile,seeds)
%RUN_MULTIRATE_ABLATION_STUDY Train all branches using identical splits.
if nargin < 1
    datasetFile = 'paper_multirate_calibrated_399.mat';
end
if nargin < 2
    seeds = [14900 14901 14902];
end
projectFolder = artifact_root();
[~,datasetStem] = fileparts(datasetFile);
modes = ["electrical","thermal","physics","fusion"];
allResults = table;
for mode = modes
    for seed = seeds
        resultFile = fullfile(projectFolder,sprintf('%s_%s_seed%d_results.csv', ...
            datasetStem,mode,seed));
        if isfile(resultFile)
            result = readtable(resultFile,'TextType','string');
        else
            result = train_multirate_fusion_classifier(datasetFile,mode,seed,false);
        end
        allResults = [allResults;result]; %#ok<AGROW>
        close all;
    end
end
writetable(allResults,fullfile(projectFolder,[datasetStem '_ablation_all_runs.csv']));
summary = groupsummary(allResults,'mode',{'mean','std'}, ...
    {'accuracy','balanced_accuracy','macro_f1'});
writetable(summary,fullfile(projectFolder,[datasetStem '_ablation_summary.csv']));
disp(summary);
end
