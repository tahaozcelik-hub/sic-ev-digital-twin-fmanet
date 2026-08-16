function [X,windowInfo,scenarioInfo] = generate_cnn_timeseries_dataset( ...
    samplesPerClass,stopTime,sampleRate,windowDuration,overlap,useParallel, ...
    batchSize,outputStem,randomSeed)
%GENERATE_CNN_TIMESERIES_DATASET Raw multichannel SiC inverter sequences.
% Example:
%   generate_cnn_timeseries_dataset(100,0.01,1e5,0.002,0.5,true,32, ...
%       'paper_cnn_400')
%
% Output X has dimensions channels-by-time-by-windows. Simulation scenarios,
% rather than individual windows, are assigned to train/validation/test.

if nargin < 1, samplesPerClass = 100; end
if nargin < 2, stopTime = 0.01; end
if nargin < 3, sampleRate = 1e5; end
if nargin < 4, windowDuration = 0.002; end
if nargin < 5, overlap = 0.5; end
if nargin < 6, useParallel = true; end
if nargin < 7, batchSize = 32; end
if nargin < 8, outputStem = 'paper_cnn_400'; end
if nargin < 9, randomSeed = 14900; end
validateattributes(samplesPerClass,{'numeric'},{'scalar','integer','>=',5});
validateattributes(overlap,{'numeric'},{'scalar','>=',0,'<',1});

projectFolder = fileparts(mfilename('fullpath'));
outputStem = char(matlab.lang.makeValidName(outputStem));
outputFile = fullfile(projectFolder,[outputStem '.mat']);
checkpointFile = fullfile(projectFolder,[outputStem '_checkpoint.mat']);
if isfile(outputFile)
    error('Output already exists: %s. Choose a new outputStem.',outputFile);
end
oldFolder = pwd;
folderCleanup = onCleanup(@() cd(oldFolder));
cd(projectFolder);
HEVPMSMDriveTestHarnessParameters;
rng(randomSeed,'twister');

model = 'SiC_EV_Electrothermal_Model';
load_system(model);
classNames = ["healthy","gate_open","rds_aging","cooling_degradation"];
numberOfRuns = samplesPerClass*numel(classNames);
scenarioInfo = createScenarios(classNames,samplesPerClass);
scenarioInfo.split = assignScenarioSplits(scenarioInfo.fault_class);

discardTime = min(0.001,0.1*stopTime);
uniformTime = discardTime:1/sampleRate:stopTime;
windowSamples = round(windowDuration*sampleRate)+1;
stepSamples = max(1,round((windowSamples-1)*(1-overlap)));
windowStarts = 1:stepSamples:(numel(uniformTime)-windowSamples+1);
if isempty(windowStarts)
    error('Window duration exceeds the usable simulation duration.');
end

channelNames = ["i_a_A","i_b_A","i_c_A","v_a_V","v_b_V","v_c_V", ...
    "rotor_speed_radps","electrical_torque_Nm", ...
    "Tj_A_C","Tj_B_C","Tj_C_C","speed_command_rpm","load_command_Nm"];
numberOfChannels = numel(channelNames);
windowsPerScenario = numel(windowStarts);
totalWindows = numberOfRuns*windowsPerScenario;
X = zeros(numberOfChannels,windowSamples,totalWindows,'single');
windowScenario = zeros(totalWindows,1);
windowNumber = zeros(totalWindows,1);
windowStartTime = zeros(totalWindows,1);
windowEndTime = zeros(totalWindows,1);
windowFaultClass = strings(totalWindows,1);
windowSplit = strings(totalWindows,1);

nextWindow = 0;
lastCompletedScenario = 0;
if isfile(checkpointFile)
    checkpoint = load(checkpointFile);
    if ~isfield(checkpoint,'randomSeed') || checkpoint.randomSeed~=randomSeed
        error('Checkpoint random seed does not match the requested run.');
    end
    X = checkpoint.X;
    scenarioInfo = checkpoint.scenarioInfo;
    windowScenario = checkpoint.windowScenario;
    windowNumber = checkpoint.windowNumber;
    windowStartTime = checkpoint.windowStartTime;
    windowEndTime = checkpoint.windowEndTime;
    windowFaultClass = checkpoint.windowFaultClass;
    windowSplit = checkpoint.windowSplit;
    nextWindow = checkpoint.nextWindow;
    lastCompletedScenario = checkpoint.lastCompletedScenario;
    fprintf('Resuming %s after scenario %d of %d.\n', ...
        outputStem,lastCompletedScenario,numberOfRuns);
end
for batchFirst = lastCompletedScenario+1:batchSize:numberOfRuns
    batchRows = batchFirst:min(batchFirst+batchSize-1,numberOfRuns);
    inputs(1,numel(batchRows)) = Simulink.SimulationInput(model); %#ok<AGROW>
    for localIndex = 1:numel(batchRows)
        row = batchRows(localIndex);
        inputs(localIndex) = scenarioInput(model,scenarioInfo(row,:),stopTime);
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
            % Re-sample only the operating point; preserve class/severity.
            scenarioInfo.rpm(row) = 1000+1000*rand;
            scenarioInfo.torque_Nm(row) = 30+30*rand;
            retryInputs(retryIndex) = scenarioInput(model,scenarioInfo(row,:),stopTime);
            fprintf('Retried scenario %d at %.0f rpm, %.1f Nm (attempt %d).\n', ...
                row,scenarioInfo.rpm(row),scenarioInfo.torque_Nm(row),retryNumber);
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
            'outputs','scenarioInfo','failedScenarioRows','-v7.3');
        error('CNN batch failed for scenario IDs: %s. Diagnostics saved.', ...
            mat2str(failedScenarioRows));
    end

    for localIndex = 1:numel(batchRows)
        row = batchRows(localIndex);
        trace = extractUniformTrace(outputs(localIndex),uniformTime, ...
            scenarioInfo.rpm(row),scenarioInfo.torque_Nm(row));
        trace = addSensorUncertainty(trace);
        for localWindow = 1:windowsPerScenario
            nextWindow = nextWindow+1;
            indices = windowStarts(localWindow) + (0:windowSamples-1);
            X(:,:,nextWindow) = single(trace(:,indices));
            windowScenario(nextWindow) = scenarioInfo.scenario_id(row);
            windowNumber(nextWindow) = localWindow;
            windowStartTime(nextWindow) = uniformTime(indices(1));
            windowEndTime(nextWindow) = uniformTime(indices(end));
            windowFaultClass(nextWindow) = scenarioInfo.fault_class(row);
            windowSplit(nextWindow) = scenarioInfo.split(row);
        end
    end
    clear outputs inputs;
    lastCompletedScenario = batchRows(end);
    save(checkpointFile,'X','scenarioInfo','windowScenario','windowNumber', ...
        'windowStartTime','windowEndTime','windowFaultClass','windowSplit', ...
        'nextWindow','lastCompletedScenario','randomSeed','-v7.3');
    fprintf('Extracted scenarios %d-%d of %d.\n',batchRows(1),batchRows(end),numberOfRuns);
end

windowInfo = table((1:totalWindows)',windowScenario,windowNumber, ...
    windowStartTime,windowEndTime,windowFaultClass,windowSplit, ...
    'VariableNames',{'window_id','scenario_id','window_number', ...
    'start_time_s','end_time_s','fault_class','split'});
configuration = struct('sampleRate',sampleRate,'stopTime',stopTime, ...
    'discardTime',discardTime,'windowDuration',windowDuration, ...
    'overlap',overlap,'windowSamples',windowSamples, ...
    'windowsPerScenario',windowsPerScenario,'randomSeed',randomSeed);
save(outputFile, ...
    'X','windowInfo','scenarioInfo','channelNames','configuration','-v7.3');
writetable(scenarioInfo,fullfile(projectFolder,[outputStem '_scenario_info.csv']));
writetable(windowInfo,fullfile(projectFolder,[outputStem '_window_info.csv']));
if isfile(checkpointFile), delete(checkpointFile); end
close_system(model,0);
fprintf('Saved %d scenarios and %d windows (%d x %d each).\n', ...
    numberOfRuns,totalWindows,numberOfChannels,windowSamples);
end

function scenarios = createScenarios(classNames,samplesPerClass)
numberOfRuns = numel(classNames)*samplesPerClass;
scenarios = table('Size',[numberOfRuns 9], ...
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
        scenarios(row,:) = {row,label,rpmCase,torqueCase,rdsCase, ...
            coolingCase,coolantCase,faultedGate,faultTime};
    end
end
end

function split = assignScenarioSplits(labels)
split = strings(numel(labels),1);
for label = unique(labels,'stable')'
    indices = find(labels==label);
    indices = indices(randperm(numel(indices)));
    nTrain = max(1,floor(0.70*numel(indices)));
    nValidation = max(1,floor(0.15*numel(indices)));
    if nTrain+nValidation >= numel(indices)
        nTrain = numel(indices)-2;
        nValidation = 1;
    end
    split(indices(1:nTrain)) = "train";
    split(indices(nTrain+(1:nValidation))) = "validation";
    split(indices(nTrain+nValidation+1:end)) = "test";
end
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

function trace = extractUniformTrace(output,targetTime,rpmCommand,torqueCommand)
logNode = output.get('simlog_electrothermal');
current = logNode.child('Current_Sensor');
motor = logNode.child('FEM_Parameterized_PMSM');
inverter = logNode.child('Three_Phase_Inverter');
nodes = {
    current.child('i_a'),current.child('i_b'),current.child('i_c'), ...
    motor.child('v_a'),motor.child('v_b'),motor.child('v_c'), ...
    motor.child('angular_velocity'),motor.child('electrical_torque'), ...
    inverter.child('SiC_Half_Bridge_A').child('junction_temperature'), ...
    inverter.child('SiC_Half_Bridge_B').child('junction_temperature'), ...
    inverter.child('SiC_Half_Bridge_C').child('junction_temperature')};
trace = zeros(13,numel(targetTime));
for channel = 1:numel(nodes)
    t = nodes{channel}.series.time;
    values = nodes{channel}.series.values;
    [uniqueTime,uniqueIndices] = unique(t,'last');
    trace(channel,:) = interp1(uniqueTime,values(uniqueIndices),targetTime, ...
        'linear','extrap');
end
trace(12,:) = rpmCommand;
trace(13,:) = torqueCommand;
end

function trace = addSensorUncertainty(trace)
gainSigma = [0.006*ones(1,6),0.002,0.005,0.001*ones(1,3),0,0]';
noiseSigma = [0.15*ones(1,3),0.8*ones(1,3),0.3,0.15, ...
    0.08*ones(1,3),0,0]';
trace = trace.*(1+gainSigma.*randn(size(trace,1),1));
trace = trace+noiseSigma.*randn(size(trace));
end

function setupWorker(projectFolder)
cd(projectFolder);
HEVPMSMDriveTestHarnessParameters;
end

function value = boundedNormal(mu,sigma,lowerBound,upperBound)
value = min(max(mu+sigma*randn,lowerBound),upperBound);
end
