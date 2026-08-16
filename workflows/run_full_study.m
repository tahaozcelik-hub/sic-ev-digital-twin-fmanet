function outputFolder = run_full_study()
%RUN_FULL_STUDY Regenerate, train, freeze, and evaluate the corrected study.
startup;
outputFolder = begin_run('full_study');
root = project_root();
config = default_config();
developmentManifest = fullfile(root,'data','manifests', ...
    'development_scenarios.csv');
blindManifest = fullfile(root,'data','manifests','blind_scenarios.csv');
developmentFile = 'development_fusion.mat';
blindFile = 'blind_fusion.mat';

generate_digital_twin_dataset(developmentManifest, ...
    erase(developmentFile,'.mat'),config);
for seed = config.referenceSeeds
    train_multirate_fusion_classifier(developmentFile,'fusion',seed,false);
    close all;
end
for seed = config.trainingSeeds
    train_fault_mechanism_aware_network(developmentFile,seed, ...
        'validation',false,'diagnostic');
    close all;
end

% The blind set is generated and opened only after the model family,
% hyperparameters, and ensemble seeds have been frozen above.
generate_digital_twin_dataset(blindManifest,erase(blindFile,'.mat'),config);
evaluate_blind_fmanet_study(developmentFile,blindFile,config.trainingSeeds);
evaluate_blind_fmanet_robustness(developmentFile,blindFile, ...
    config.trainingSeeds);
fprintf('Corrected full study completed: %s\n',outputFolder);
end
