function dataset = generate_electrothermal_dataset_parsim( ...
    samplesPerClass,stopTime,useParallel,outputStem,saveRawOutputs,batchSize, ...
    randomSeed)
%GENERATE_ELECTROTHERMAL_DATASET_PARSIM Batched SiC fault-feature dataset.
% Example:
%   generate_electrothermal_dataset_parsim(100,0.01,true, ...
%       'paper_classical_400',false,32)

if nargin < 1, samplesPerClass = 20; end
if nargin < 2, stopTime = 0.01; end
if nargin < 3, useParallel = true; end
if nargin < 4, outputStem = 'paper_classical_400'; end
if nargin < 5, saveRawOutputs = false; end
if nargin < 6, batchSize = 32; end
if nargin < 7, randomSeed = 14900; end
if saveRawOutputs
    warning(['Raw SimulationOutput saving is disabled in batched mode to prevent ' ...
        'out-of-memory errors. Use generate_cnn_timeseries_dataset for signals.']);
end

projectFolder = fileparts(mfilename('fullpath'));
oldFolder = pwd;
folderCleanup = onCleanup(@() cd(oldFolder));
cd(projectFolder);
HEVPMSMDriveTestHarnessParameters;
rng(randomSeed,'twister');

outputStem = char(matlab.lang.makeValidName(outputStem));
csvFile = fullfile(projectFolder,[outputStem '.csv']);
matFile = fullfile(projectFolder,[outputStem '.mat']);
checkpointFile = fullfile(projectFolder,[outputStem '_checkpoint.mat']);
if isfile(csvFile) || isfile(matFile)
    error(['Output %s already exists. Delete/rename it intentionally or use a ' ...
        'different outputStem.'],outputStem);
end

model = 'SiC_EV_Electrothermal_Model';
load_system(model);
classNames = ["healthy","gate_open","rds_aging","cooling_degradation"];
numberOfRuns = samplesPerClass*numel(classNames);
metadata = createScenarios(classNames,samplesPerClass);
features = emptyFeatureTable(numberOfRuns);
lastCompletedScenario = 0;

if isfile(checkpointFile)
    saved = load(checkpointFile,'metadata','features','lastCompletedScenario', ...
        'samplesPerClass','stopTime','randomSeed');
    if saved.samplesPerClass ~= samplesPerClass || saved.stopTime ~= stopTime || ...
            ~isfield(saved,'randomSeed') || saved.randomSeed ~= randomSeed
        error('Checkpoint settings do not match the requested run.');
    end
    metadata = saved.metadata;
    features = saved.features;
    lastCompletedScenario = saved.lastCompletedScenario;
    fprintf('Resuming %s after scenario %d of %d.\n', ...
        outputStem,lastCompletedScenario,numberOfRuns);
end

for batchFirst = lastCompletedScenario+1:batchSize:numberOfRuns
    batchRows = batchFirst:min(batchFirst+batchSize-1,numberOfRuns);
    inputs(1,numel(batchRows)) = Simulink.SimulationInput(model); %#ok<AGROW>
    for localIndex = 1:numel(batchRows)
        inputs(localIndex) = scenarioInput(model,metadata(batchRows(localIndex),:),stopTime);
    end

    if useParallel && license('test','Distrib_Computing_Toolbox')
        outputs = parsim(inputs,'ShowProgress','on','UseFastRestart','off', ...
            'SetupFcn',@() setupWorker(projectFolder));
    else
        outputs = sim(inputs,'ShowProgress','on','UseFastRestart','off');
    end

    failed = find(arrayfun(@(out) ~isempty(out.ErrorMessage),outputs));
    retryNumber = 0;
    while ~isempty(failed) && retryNumber < 3
        retryNumber = retryNumber+1;
        retryInputs(1,numel(failed)) = Simulink.SimulationInput(model); %#ok<AGROW>
        for retryIndex = 1:numel(failed)
            failedLocalIndex = failed(retryIndex);
            row = batchRows(failedLocalIndex);
            % Preserve the class and fault severity, but move an unstable
            % operating point into the verified speed/torque envelope.
            metadata.rpm(row) = 1000+1000*rand;
            metadata.torque_Nm(row) = 30+30*rand;
            retryInputs(retryIndex) = scenarioInput(model,metadata(row,:),stopTime);
            fprintf('Retried scenario %d at %.0f rpm, %.1f Nm (attempt %d).\n', ...
                row,metadata.rpm(row),metadata.torque_Nm(row),retryNumber);
        end
        if useParallel && license('test','Distrib_Computing_Toolbox')
            retryOutputs = parsim(retryInputs,'ShowProgress','on', ...
                'UseFastRestart','off','SetupFcn',@() setupWorker(projectFolder));
        else
            retryOutputs = sim(retryInputs,'ShowProgress','on','UseFastRestart','off');
        end
        for retryIndex = 1:numel(failed)
            outputs(failed(retryIndex)) = retryOutputs(retryIndex);
        end
        clear retryInputs retryOutputs;
        failed = find(arrayfun(@(out) ~isempty(out.ErrorMessage),outputs));
    end
    if ~isempty(failed)
        failedScenarioRows = batchRows(failed);
        save(fullfile(projectFolder,[outputStem '_failed_batch.mat']), ...
            'outputs','metadata','failedScenarioRows','-v7.3');
        error('Batch failed for scenario IDs %s. Diagnostics saved.', ...
            mat2str(failedScenarioRows));
    end

    for localIndex = 1:numel(batchRows)
        row = batchRows(localIndex);
        featureRow = extractFeatures(outputs(localIndex));
        featureRow = addFeatureNoise(featureRow,metadata.scenario_id(row), ...
            randomSeed);
        features(row,:) = num2cell(featureRow);
    end
    clear outputs inputs;

    lastCompletedScenario = batchRows(end);
    save(checkpointFile,'metadata','features','lastCompletedScenario', ...
        'samplesPerClass','stopTime','randomSeed','-v7.3');
    fprintf('Checkpoint saved: scenarios %d-%d of %d.\n', ...
        batchRows(1),batchRows(end),numberOfRuns);
end

dataset = [metadata features];
writetable(dataset,csvFile);
save(matFile,'dataset','stopTime','samplesPerClass','randomSeed','-v7.3');
if isfile(checkpointFile), delete(checkpointFile); end
close_system(model,0);
fprintf('Saved %d electro-thermal scenarios to %s.csv\n',height(dataset),outputStem);
end

function metadata = createScenarios(classNames,samplesPerClass)
numberOfRuns = samplesPerClass*numel(classNames);
metadata = table('Size',[numberOfRuns 9], ...
    'VariableTypes',{'double','string','double','double','double','double', ...
    'double','double','double'}, ...
    'VariableNames',{'scenario_id','fault_class','rpm','torque_Nm', ...
    'rds_scale','cooling_h','coolant_C','faulted_gate','fault_time_s'});
row = 0;
for classIndex = 1:numel(classNames)
    for sampleIndex = 1:samplesPerClass
        row = row+1;
        label = classNames(classIndex);
        rpmCase = 1000+1400*rand;
        torqueCase = 30+40*rand;
        rdsCase = boundedNormal(1.02,0.07,0.88,1.18);
        coolingCase = boundedNormal(3300,500,2300,4400);
        coolantCase = boundedNormal(60,4,48,72);
        faultedGate = 0;
        faultTime = NaN;
        switch label
            case "gate_open"
                faultedGate = randi(6);
                faultTime = 0;
            case "rds_aging"
                rdsCase = boundedNormal(1.34,0.13,1.10,1.65);
            case "cooling_degradation"
                coolingCase = boundedNormal(1650,600,550,2800);
                coolantCase = boundedNormal(66,6,52,82);
        end
        metadata(row,:) = {row,label,rpmCase,torqueCase,rdsCase, ...
            coolingCase,coolantCase,faultedGate,faultTime};
    end
end
end

function features = emptyFeatureTable(numberOfRuns)
features = table('Size',[numberOfRuns 21], ...
    'VariableTypes',repmat({'double'},1,21), ...
    'VariableNames',{'max_temperature_C','temperature_rise_C', ...
    'temperature_slope_Cps','A_final_temperature_C','B_final_temperature_C', ...
    'C_final_temperature_C','A_S1_energy_J','A_S2_energy_J','B_S1_energy_J', ...
    'B_S2_energy_J','C_S1_energy_J','C_S2_energy_J','A_S1_mean_loss_W', ...
    'A_S2_mean_loss_W','B_S1_mean_loss_W','B_S2_mean_loss_W', ...
    'C_S1_mean_loss_W','C_S2_mean_loss_W','energy_phase_imbalance', ...
    'loss_phase_imbalance','thermal_trip'});
end

function input = scenarioInput(model,row,stopTime)
gateTimes = 1e9*ones(1,6);
if row.faulted_gate > 0, gateTimes(row.faulted_gate) = row.fault_time_s; end
input = Simulink.SimulationInput(model);
input = input.setModelParameter('StopTime',num2str(stopTime,17));
input = input.setVariable('rpm0',row.rpm);
input = input.setVariable('torque0',row.torque_Nm);
input = input.setVariable('sic_rds_scale',row.rds_scale);
input = input.setVariable('sic_cooling_h',row.cooling_h);
input = input.setVariable('sic_coolant_K',row.coolant_C+273.15);
input = input.setVariable('fault_gate_times',gateTimes);
input = input.setVariable('sic_trip_temperature_C',150);
end

function featureRow = addFeatureNoise(featureRow,scenarioId,randomSeed)
stream = RandStream('mt19937ar','Seed',randomSeed+scenarioId);
featureRow(1:6) = featureRow(1:6)+0.15*randn(stream,1,6);
featureRow(7:12) = featureRow(7:12).*(1+0.015*randn(stream,1,6));
featureRow(13:18) = featureRow(13:18).*(1+0.02*randn(stream,1,6));
end

function value = boundedNormal(mu,sigma,lowerBound,upperBound)
value = min(max(mu+sigma*randn,lowerBound),upperBound);
end

function setupWorker(projectFolder)
cd(projectFolder);
HEVPMSMDriveTestHarnessParameters;
end

function row = extractFeatures(output)
temperatureSeries = output.get('max_junction_temperature_C');
tripSeries = output.get('thermal_trip_latched');
t = temperatureSeries.Time;
temperature = temperatureSeries.Data;
tail = max(1,floor(numel(t)/2)):numel(t);
coefficient = polyfit(t(tail),temperature(tail),1);

logNode = output.get('simlog_electrothermal');
inverterNode = logNode.child('Three_Phase_Inverter');
finalTemperature = zeros(1,3);
switchEnergy = zeros(1,6);
meanLoss = zeros(1,6);
phaseEnergy = zeros(1,3);
phaseLoss = zeros(1,3);
column = 0;
for leg = 1:3
    bridge = inverterNode.child(['SiC_Half_Bridge_' char('A'+leg-1)]);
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
energyImbalance = std(phaseEnergy)/(mean(abs(phaseEnergy))+eps);
lossImbalance = std(phaseLoss)/(mean(abs(phaseLoss))+eps);
tripValue = any(tripSeries.Data>0.5);
row = [max(temperature),temperature(end)-temperature(1),coefficient(1), ...
    finalTemperature,switchEnergy,meanLoss,energyImbalance,lossImbalance,tripValue];
end
