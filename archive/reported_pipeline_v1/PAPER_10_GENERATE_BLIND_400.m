%% Generate an untouched 400-scenario confirmation set (seed 314159)
clear; clc; close all;
projectFolder = fileparts(mfilename('fullpath'));
cd(projectFolder);
blindSeed = 314159;
if ~isfile('paper_blind_classical_400.csv') || ...
        ~isfile('paper_blind_classical_400.mat')
    generate_electrothermal_dataset_parsim(100,0.01,true, ...
        'paper_blind_classical_400',false,24,blindSeed);
end
releasePool();
if ~isfile('paper_blind_cnn_400.mat')
    generate_cnn_timeseries_dataset(100,0.01,1e5,0.002,0.5,true,24, ...
        'paper_blind_cnn_400',blindSeed);
end
validate_cnn_dataset('paper_blind_cnn_400.mat',400);
releasePool();
blindFusion = 'paper_blind_multirate_calibrated100ms_400.mat';
if ~isfile(blindFusion)
    % Uses the already frozen training-set thermal calibration.
    build_multirate_fusion_dataset('paper_blind_cnn_400.mat', ...
        'paper_blind_classical_400.csv',blindFusion,0.1);
end
fprintf('Blind dataset is ready. Do not retrain or tune models on this file.\n');

function releasePool()
pool = gcp('nocreate');
if ~isempty(pool), delete(pool); end
end
