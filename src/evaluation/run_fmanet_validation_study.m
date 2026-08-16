function summary = run_fmanet_validation_study(datasetFile,seeds)
%RUN_FMANET_VALIDATION_STUDY Validation-only seed and architectural study.
if nargin < 1, datasetFile = 'paper_multirate_calibrated100ms_1000.mat'; end
if nargin < 2, seeds = [26000 26001 26002]; end
projectFolder = artifact_root();
[~,datasetStem] = fileparts(datasetFile);
allResults = table;
for seed = seeds
    file = fullfile(projectFolder,sprintf( ...
        '%s_fmanet_full_v_seed%d_results.csv',datasetStem,seed));
    if isfile(file)
        result = readtable(file,'TextType','string');
    else
        result = train_fault_mechanism_aware_network(datasetFile,seed, ...
            'validation',false,'full');
    end
    allResults = [allResults;result]; %#ok<AGROW>
    close all;
end
summary = groupsummary(allResults,'variant',{'mean','std'}, ...
    {'accuracy','balanced_accuracy','macro_f1','nll','brier','ece'});
writetable(allResults,fullfile(projectFolder, ...
    [datasetStem '_fmanet_validation_all_seeds.csv']));
writetable(summary,fullfile(projectFolder, ...
    [datasetStem '_fmanet_validation_seed_summary.csv']));
disp(summary);
end
