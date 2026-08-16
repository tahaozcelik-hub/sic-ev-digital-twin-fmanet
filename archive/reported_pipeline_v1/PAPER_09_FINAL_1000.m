%% FINAL PAPER DATASET - 1000 scenarios (250 per class)
% This script is checkpointed and safe to rerun after interruption.
clear; clc; close all;
projectFolder = fileparts(mfilename('fullpath'));
cd(projectFolder);
seeds = [14900 14901 14902];

if ~isfile('paper_classical_1000.csv') || ~isfile('paper_classical_1000.mat')
    generate_electrothermal_dataset_parsim(250,0.01,true, ...
        'paper_classical_1000',false,24);
end
releasePool();
if ~isfile('paper_cnn_1000.mat')
    generate_cnn_timeseries_dataset(250,0.01,1e5,0.002,0.5,true,24, ...
        'paper_cnn_1000');
end
validate_cnn_dataset('paper_cnn_1000.mat',1000);
releasePool();

validate_reduced_thermal_model('paper_cnn_1000.mat', ...
    'paper_classical_1000.csv');
if ~isfile('paper_thermal_long_horizon_validation_1000.mat')
    validate_long_horizon_thermal_model('paper_cnn_1000.mat',0.1, ...
        'paper_thermal_long_horizon_validation_1000');
end
releasePool();
if ~isfile('paper_cnn_1000_cnn_model.mat')
    train_cnn_fault_classifier('paper_cnn_1000.mat',false);
end
fusionFile = 'paper_multirate_calibrated100ms_1000.mat';
if ~isfile(fusionFile)
    build_multirate_fusion_dataset('paper_cnn_1000.mat', ...
        'paper_classical_1000.csv',fusionFile,0.1);
end
train_fusion_split_classical_baselines(fusionFile);
run_multirate_ablation_study(fusionFile,seeds);
summarize_ieee_experiments(fusionFile);
evaluate_fusion_robustness(fusionFile,seeds);
measure_fusion_efficiency(fusionFile,seeds(1));

oodFile = build_operating_region_split(fusionFile);
train_fusion_split_classical_baselines(oodFile);
run_multirate_ablation_study(oodFile,seeds);
summarize_ieee_experiments(oodFile);

function releasePool()
pool = gcp('nocreate');
if ~isempty(pool), delete(pool); end
end
