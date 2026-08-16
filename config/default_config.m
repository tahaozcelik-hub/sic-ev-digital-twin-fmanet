function config = default_config()
%DEFAULT_CONFIG Canonical simulation and study settings.
config = struct;
config.model = 'SiC_EV_Electrothermal_Model';
config.stopTime = 0.01;
config.sampleRate = 1e5;
config.discardTime = 0.001;
config.thermalDuration = 0.1;
config.thermalSamples = 201;
config.batchSize = 24;
config.useParallel = true;
config.maxRetries = 3;
config.sensorSeed = 25000;
config.featureNoiseSeed = 14900;
config.thermalNoiseSeed = 35000;
config.calibrationFile = fullfile(project_root(),'data','calibration', ...
    'paper_thermal_calibration.mat');
config.trainingSeeds = [26000 26001 26002];
config.referenceSeeds = [14900 14901 14902];
config.blindSeed = 314159;
end
