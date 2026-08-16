function dataset = generate_digital_twin_dataset(manifestFile,outputStem,config)
%GENERATE_DIGITAL_TWIN_DATASET Simulate each frozen scenario exactly once.
% Electrical sequences, loss features, and thermal trajectories are derived
% from the same SimulationOutput. Retries preserve every scenario parameter.

if nargin < 1
    manifestFile = fullfile(project_root(),'data','manifests', ...
        'smoke_scenarios.csv');
end
if nargin < 2, outputStem = 'smoke_fusion'; end
if nargin < 3, config = default_config(); end
manifestFile = char(manifestFile);
outputStem = char(matlab.lang.makeValidName(outputStem));
scenarioInfo = validate_scenario_manifest( ...
    readtable(manifestFile,'TextType','string'));
outputFolder = artifact_root();
outputFile = fullfile(outputFolder,[outputStem '.mat']);
checkpointFile = fullfile(outputFolder,[outputStem '_checkpoint.mat']);
if isfile(outputFile)
    error('SiCEV:OutputExists','Output already exists: %s',outputFile);
end

numberOfScenarios = height(scenarioInfo);
uniformTime = config.discardTime:1/config.sampleRate:config.stopTime;
electrical = zeros(8,numel(uniformTime),numberOfScenarios,'single');
baseFeatures = zeros(numberOfScenarios,20);
completed = false(numberOfScenarios,1);
if isfile(checkpointFile)
    saved = load(checkpointFile,'scenarioInfo','electrical', ...
        'baseFeatures','completed','config');
    if ~isequaln(saved.scenarioInfo,scenarioInfo) || ...
            ~isequaln(saved.config,config)
        error('SiCEV:CheckpointMismatch', ...
            'Checkpoint manifest or configuration does not match.');
    end
    electrical = saved.electrical;
    baseFeatures = saved.baseFeatures;
    completed = saved.completed;
end

root = project_root();
modelFolder = fullfile(root,'models','simulink');
oldFolder = pwd;
folderCleanup = onCleanup(@() cd(oldFolder));
cd(modelFolder);
initialize_drive_parameters;
load_system(config.model);
pending = find(~completed);
for batchStart = 1:config.batchSize:numel(pending)
    rows = pending(batchStart:min(batchStart+config.batchSize-1,numel(pending)));
    inputs = make_inputs(config.model,scenarioInfo(rows,:),config.stopTime);
    outputs = run_batch(inputs,config,root);
    failed = find(arrayfun(@(item) ~isempty(item.ErrorMessage),outputs));
    attempt = 0;
    while ~isempty(failed) && attempt < config.maxRetries
        attempt = attempt+1;
        retryRows = rows(failed);
        retryInputs = make_inputs(config.model,scenarioInfo(retryRows,:), ...
            config.stopTime);
        retryOutputs = run_batch(retryInputs,config,root);
        for index = 1:numel(failed)
            outputs(failed(index)) = retryOutputs(index);
        end
        failed = find(arrayfun(@(item) ~isempty(item.ErrorMessage),outputs));
    end
    if ~isempty(failed)
        failedRows = rows(failed);
        write_failure_report(outputFolder,outputStem, ...
            scenarioInfo(failedRows,:),outputs(failed));
        error('SiCEV:SimulationFailed', ...
            'Persistent failures for scenario IDs %s.', ...
            mat2str(scenarioInfo.scenario_id(failedRows)'));
    end
    for localIndex = 1:numel(rows)
        row = rows(localIndex);
        trace = extract_uniform_trace(outputs(localIndex),uniformTime, ...
            scenarioInfo.rpm(row),scenarioInfo.torque_Nm(row));
        trace = add_sensor_uncertainty(trace,scenarioInfo.scenario_id(row), ...
            config.sensorSeed);
        electrical(:,:,row) = single(trace(1:8,:));
        features = extract_base_features(outputs(localIndex));
        baseFeatures(row,:) = add_feature_uncertainty(features, ...
            scenarioInfo.scenario_id(row),config.featureNoiseSeed);
        completed(row) = true;
    end
    clear outputs inputs
    save(checkpointFile,'scenarioInfo','electrical','baseFeatures', ...
        'completed','config','-v7.3');
    fprintf('Completed %d of %d frozen scenarios.\n',sum(completed), ...
        numberOfScenarios);
end
close_system(config.model,0);

[thermal,thermalTime] = build_thermal_sequences(baseFeatures,scenarioInfo, ...
    config);
statistics = extract_electrical_statistics(electrical);
physicsFeatures = [baseFeatures statistics scenarioInfo.rpm ...
    scenarioInfo.torque_Nm];
featureNames = feature_names();
labels = categorical(scenarioInfo.fault_class);
split = scenarioInfo.split;
fusionScenarioInfo = scenarioInfo;
electricalChannelNames = ["i_a_A","i_b_A","i_c_A","v_a_V", ...
    "v_b_V","v_c_V","rotor_speed_radps","electrical_torque_Nm"];
configuration = struct('generatorVersion','2.0.0', ...
    'singleSimulationPerScenario',true, ...
    'electricalSamples',numel(uniformTime), ...
    'electricalSampleRate',config.sampleRate, ...
    'electricalDuration',uniformTime(end)-uniformTime(1), ...
    'electricalTime',uniformTime, ...
    'thermalSamples',numel(thermalTime), ...
    'thermalDuration',thermalTime(end), ...
    'thermalTime',thermalTime, ...
    'sensorSeed',config.sensorSeed, ...
    'featureNoiseSeed',config.featureNoiseSeed, ...
    'thermalNoiseSeed',config.thermalNoiseSeed, ...
    'sourceManifest',manifestFile);
save(outputFile,'electrical','thermal','physicsFeatures','labels','split', ...
    'fusionScenarioInfo','electricalChannelNames','featureNames', ...
    'configuration','-v7.3');
if isfile(checkpointFile), delete(checkpointFile); end
dataset = struct('electrical',electrical,'thermal',thermal, ...
    'physicsFeatures',physicsFeatures,'labels',labels,'split',split, ...
    'scenarioInfo',scenarioInfo,'configuration',configuration);
fprintf('Saved %d traceable scenarios to %s.\n',numberOfScenarios,outputFile);
end

function inputs = make_inputs(model,rows,stopTime)
inputs(1,height(rows)) = Simulink.SimulationInput(model);
for index = 1:height(rows)
    gateTimes = 1e9*ones(1,6);
    if rows.faulted_gate(index) > 0
        gateTimes(rows.faulted_gate(index)) = rows.fault_time_s(index);
    end
    input = Simulink.SimulationInput(model);
    input = input.setModelParameter('StopTime',num2str(stopTime,17));
    input = input.setVariable('rpm0',rows.rpm(index));
    input = input.setVariable('torque0',rows.torque_Nm(index));
    input = input.setVariable('sic_rds_scale',rows.rds_scale(index));
    input = input.setVariable('sic_cooling_h',rows.cooling_h(index));
    input = input.setVariable('sic_coolant_K',rows.coolant_C(index)+273.15);
    input = input.setVariable('fault_gate_times',gateTimes);
    input = input.setVariable('sic_trip_temperature_C',150);
    inputs(index) = input;
end
end

function outputs = run_batch(inputs,config,root)
if config.useParallel && license('test','Distrib_Computing_Toolbox')
    outputs = parsim(inputs,'ShowProgress','on','UseFastRestart','off', ...
        'SetupFcn',@() setup_worker(root));
else
    outputs = sim(inputs,'ShowProgress','on','UseFastRestart','off');
end
end

function setup_worker(root)
addpath(genpath(fullfile(root,'src')));
addpath(fullfile(root,'models','simulink'));
cd(fullfile(root,'models','simulink'));
initialize_drive_parameters;
end

function trace = extract_uniform_trace(output,targetTime,rpmCommand,torqueCommand)
logNode = output.get('simlog_electrothermal');
current = logNode.child('Current_Sensor');
motor = logNode.child('FEM_Parameterized_PMSM');
inverter = logNode.child('Three_Phase_Inverter');
nodes = {current.child('i_a'),current.child('i_b'),current.child('i_c'), ...
    motor.child('v_a'),motor.child('v_b'),motor.child('v_c'), ...
    motor.child('angular_velocity'),motor.child('electrical_torque'), ...
    inverter.child('SiC_Half_Bridge_A').child('junction_temperature'), ...
    inverter.child('SiC_Half_Bridge_B').child('junction_temperature'), ...
    inverter.child('SiC_Half_Bridge_C').child('junction_temperature')};
trace = zeros(13,numel(targetTime));
for channel = 1:numel(nodes)
    time = nodes{channel}.series.time;
    values = nodes{channel}.series.values;
    [time,indices] = unique(time,'last');
    trace(channel,:) = interp1(time,values(indices),targetTime, ...
        'linear','extrap');
end
trace(12,:) = rpmCommand;
trace(13,:) = torqueCommand;
end

function trace = add_sensor_uncertainty(trace,scenarioId,seed)
stream = RandStream('mt19937ar','Seed',seed+scenarioId);
gainSigma = [0.006*ones(1,6),0.002,0.005,0.001*ones(1,3),0,0]';
noiseSigma = [0.15*ones(1,3),0.8*ones(1,3),0.3,0.15, ...
    0.08*ones(1,3),0,0]';
trace = trace.*(1+gainSigma.*randn(stream,size(trace,1),1));
trace = trace+noiseSigma.*randn(stream,size(trace,1),size(trace,2));
end

function row = extract_base_features(output)
temperatureSeries = output.get('max_junction_temperature_C');
time = temperatureSeries.Time;
temperature = temperatureSeries.Data;
tail = max(1,floor(numel(time)/2)):numel(time);
coefficient = polyfit(time(tail),temperature(tail),1);
logNode = output.get('simlog_electrothermal');
inverter = logNode.child('Three_Phase_Inverter');
finalTemperature = zeros(1,3);
switchEnergy = zeros(1,6);
meanLoss = zeros(1,6);
phaseEnergy = zeros(1,3);
phaseLoss = zeros(1,3);
column = 0;
for leg = 1:3
    bridge = inverter.child(['SiC_Half_Bridge_' char('A'+leg-1)]);
    values = bridge.child('junction_temperature').series.values;
    finalTemperature(leg) = values(end);
    for device = 1:2
        column = column+1;
        deviceNode = bridge.child(sprintf('S%d',device));
        energy = deviceNode.child('accumulatedSwitchingLosses').series.values;
        power = deviceNode.child('power_dissipated').series.values;
        switchEnergy(column) = energy(end);
        meanLoss(column) = mean(power);
    end
    phaseEnergy(leg) = sum(switchEnergy(2*leg-1:2*leg));
    phaseLoss(leg) = sum(meanLoss(2*leg-1:2*leg));
end
row = [max(temperature),temperature(end)-temperature(1),coefficient(1), ...
    finalTemperature,switchEnergy,meanLoss, ...
    std(phaseEnergy)/(mean(abs(phaseEnergy))+eps), ...
    std(phaseLoss)/(mean(abs(phaseLoss))+eps)];
end

function row = add_feature_uncertainty(row,scenarioId,seed)
stream = RandStream('mt19937ar','Seed',seed+scenarioId);
row(1:6) = row(1:6)+0.15*randn(stream,1,6);
row(7:12) = row(7:12).*(1+0.015*randn(stream,1,6));
row(13:18) = row(13:18).*(1+0.02*randn(stream,1,6));
end

function [thermal,time] = build_thermal_sequences(features,scenarios,config)
time = linspace(0,config.thermalDuration,config.thermalSamples);
thermal = zeros(3,numel(time),height(scenarios),'single');
calibration = ones(3,1);
if isfile(config.calibrationFile)
    saved = load(config.calibrationFile,'calibrationCoefficients');
    calibration = saved.calibrationCoefficients(:);
end
resistance = [.006 .012 .020 .032];
timeConstant = [1e-4 2e-3 .03 .5];
foster = zeros(size(time));
for branch = 1:numel(resistance)
    foster = foster+resistance(branch)*(1-exp(-time/timeConstant(branch)));
end
for scenario = 1:height(scenarios)
    switching = [sum(features(scenario,7:8)), ...
        sum(features(scenario,9:10)),sum(features(scenario,11:12))];
    conduction = [sum(features(scenario,13:14)), ...
        sum(features(scenario,15:16)),sum(features(scenario,17:18))];
    legPower = max(0,(conduction+switching/config.stopTime)/2);
    convectionResistance = 1/(scenarios.cooling_h(scenario)*0.01);
    convection = convectionResistance*(1-exp(-time/0.25));
    coolantWarmup = 1-exp(-time/0.5);
    initialTemperature = features(scenario,4:6);
    stream = RandStream('mt19937ar','Seed', ...
        config.thermalNoiseSeed+scenarios.scenario_id(scenario));
    for leg = 1:3
        values = initialTemperature(leg) + ...
            calibration(1)*(scenarios.coolant_C(scenario)- ...
            initialTemperature(leg))*coolantWarmup + ...
            calibration(2)*legPower(leg)*foster + ...
            calibration(3)*legPower(leg)*convection;
        values = values+0.08*randn(stream,1,numel(time));
        thermal(leg,:,scenario) = single(values);
    end
end
end

function statistics = extract_electrical_statistics(electrical)
statistics = zeros(size(electrical,3),17);
for scenario = 1:size(electrical,3)
    signal = double(electrical(:,:,scenario));
    currentRms = sqrt(mean(signal(1:3,:).^2,2))';
    currentPeakToPeak = (max(signal(1:3,:),[],2)- ...
        min(signal(1:3,:),[],2))';
    currentImbalance = std(currentRms)/(mean(currentRms)+eps);
    voltageRms = sqrt(mean(signal(4:6,:).^2,2))';
    voltagePeakToPeak = (max(signal(4:6,:),[],2)- ...
        min(signal(4:6,:),[],2))';
    speedStats = [mean(signal(7,:)) std(signal(7,:))];
    torqueStats = [mean(signal(8,:)) std(signal(8,:))];
    statistics(scenario,:) = [currentRms currentPeakToPeak ...
        currentImbalance voltageRms voltagePeakToPeak speedStats torqueStats];
end
end

function names = feature_names()
names = ["max_temperature_C";"temperature_rise_C"; ...
    "temperature_slope_Cps";"A_final_temperature_C"; ...
    "B_final_temperature_C";"C_final_temperature_C"; ...
    "A_S1_energy_J";"A_S2_energy_J";"B_S1_energy_J";"B_S2_energy_J"; ...
    "C_S1_energy_J";"C_S2_energy_J";"A_S1_mean_loss_W"; ...
    "A_S2_mean_loss_W";"B_S1_mean_loss_W";"B_S2_mean_loss_W"; ...
    "C_S1_mean_loss_W";"C_S2_mean_loss_W"; ...
    "energy_phase_imbalance";"loss_phase_imbalance"; ...
    "ia_rms";"ib_rms";"ic_rms";"ia_peak_to_peak"; ...
    "ib_peak_to_peak";"ic_peak_to_peak";"current_rms_imbalance"; ...
    "va_rms";"vb_rms";"vc_rms";"va_peak_to_peak"; ...
    "vb_peak_to_peak";"vc_peak_to_peak";"speed_mean";"speed_std"; ...
    "torque_mean";"torque_std";"speed_command_rpm";"load_command_Nm"];
end

function write_failure_report(folder,stem,scenarios,outputs)
messages = strings(height(scenarios),1);
for index = 1:height(scenarios)
    messages(index) = string(outputs(index).ErrorMessage);
end
report = [scenarios table(messages,'VariableNames',{'error_message'})];
writetable(report,fullfile(folder,[stem '_failed_scenarios.csv']));
end
