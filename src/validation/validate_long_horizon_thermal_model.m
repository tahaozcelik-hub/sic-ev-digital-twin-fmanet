function summary = validate_long_horizon_thermal_model(cnnFile,duration,outputStem)
%VALIDATE_LONG_HORIZON_THERMAL_MODEL Independent 0.1 s Simscape check.
% Two held-out scenarios per class are re-simulated. Calibration parameters
% are never refitted here.
if nargin < 1, cnnFile = 'paper_cnn_400.mat'; end
if nargin < 2, duration = 0.1; end
if nargin < 3, outputStem = 'paper_thermal_long_horizon_validation'; end
projectFolder = artifact_root();
source = load(fullfile(projectFolder,cnnFile),'scenarioInfo');
calibrated = load(fullfile(projectFolder,'paper_thermal_calibration.mat'), ...
    'calibrationCoefficients');
rows = [];
classNames = unique(source.scenarioInfo.fault_class,'stable');
for classIndex = 1:numel(classNames)
    candidates = find(source.scenarioInfo.fault_class==classNames(classIndex) & ...
        source.scenarioInfo.split=="test");
    % Simscape may reject an isolated operating point because a nonlinear
    % thermal state becomes numerically nonphysical. Simulate one reserve
    % case per class, then retain the first two successful held-out cases.
    rows = [rows;candidates(1:min(3,numel(candidates)))]; %#ok<AGROW>
end
scenarioInfo = source.scenarioInfo(rows,:);
time = linspace(0,duration,501);
actual = zeros(3,numel(time),height(scenarioInfo));
predicted = zeros(size(actual));
successful = false(height(scenarioInfo),1);
failureMessage = strings(height(scenarioInfo),1);

oldFolder = pwd;
folderCleanup = onCleanup(@() cd(oldFolder));
repositoryRoot = project_root();
cd(fullfile(repositoryRoot,'models','simulink'));
initialize_drive_parameters;
model = 'SiC_EV_Electrothermal_Model';
load_system(model);
Rth = [.006 .012 .020 .032];
tau = [1e-4 2e-3 .03 .5];
foster = zeros(size(time));
for branch = 1:numel(Rth)
    foster = foster+Rth(branch)*(1-exp(-time/tau(branch)));
end
coefficients = calibrated.calibrationCoefficients;
inputs(1,height(scenarioInfo)) = Simulink.SimulationInput(model);
for scenario = 1:height(scenarioInfo)
    inputs(scenario) = makeInput(model,scenarioInfo(scenario,:),duration);
end
if license('test','Distrib_Computing_Toolbox')
    outputs = parsim(inputs,'ShowProgress','on','UseFastRestart','off', ...
        'SetupFcn',@() setupWorker(repositoryRoot));
else
    outputs = sim(inputs,'ShowProgress','on','UseFastRestart','off');
end
for scenario = 1:height(scenarioInfo)
    output = outputs(scenario);
    if ~isempty(output.ErrorMessage)
        failureMessage(scenario) = string(output.ErrorMessage);
        warning('ThermalValidation:NumericalExclusion', ...
            'Scenario %d (%s) excluded after Simscape error: %s', ...
            scenarioInfo.scenario_id(scenario), ...
            scenarioInfo.fault_class(scenario),output.ErrorMessage);
        continue;
    end
    inverter = output.get('simlog_electrothermal').child( ...
        'Three_Phase_Inverter');
    for leg = 1:3
        bridge = inverter.child(['SiC_Half_Bridge_' char('A'+leg-1)]);
        temperatureSeries = bridge.child('junction_temperature').series;
        actual(leg,:,scenario) = interp1(temperatureSeries.time, ...
            temperatureSeries.values,time,'linear','extrap');
        p1 = bridge.child('S1').child('power_dissipated').series.values;
        p2 = bridge.child('S2').child('power_dissipated').series.values;
        meanPerSwitchPower = max(0,(mean(p1)+mean(p2))/2);
        convectionResistance = 1/(scenarioInfo.cooling_h(scenario)*0.01);
        coolantWarmup = 1-exp(-time/0.5);
        convection = convectionResistance*(1-exp(-time/0.25));
        initial = actual(leg,1,scenario);
        predicted(leg,:,scenario) = initial + ...
            coefficients(1)*(scenarioInfo.coolant_C(scenario)-initial)*coolantWarmup + ...
            coefficients(2)*meanPerSwitchPower*foster + ...
            coefficients(3)*meanPerSwitchPower*convection;
    end
    fprintf('Long thermal validation: %d/%d, scenario %d.\n',scenario, ...
        height(scenarioInfo),scenarioInfo.scenario_id(scenario));
    successful(scenario) = true;
end

selected = false(height(scenarioInfo),1);
for classIndex = 1:numel(classNames)
    validRows = find(successful & ...
        scenarioInfo.fault_class==classNames(classIndex));
    if numel(validRows)<2
        error('ThermalValidation:InsufficientValidCases', ...
            'Only %d valid long-horizon cases remain for class %s.', ...
            numel(validRows),classNames(classIndex));
    end
    selected(validRows(1:2)) = true;
end
failedScenarioInfo = scenarioInfo(~successful,:);
failedScenarioInfo.failure_message = failureMessage(~successful);
if ~isempty(failedScenarioInfo)
    writetable(failedScenarioInfo,fullfile(projectFolder, ...
        [outputStem '_numerical_exclusions.csv']));
end
scenarioInfo = scenarioInfo(selected,:);
actual = actual(:,:,selected);
predicted = predicted(:,:,selected);
labels = categorical(scenarioInfo.fault_class);
class = string(classNames);
rmse_C = zeros(numel(classNames),1);
mae_C = zeros(numel(classNames),1);
for classIndex = 1:numel(classNames)
    errorSignal = predicted(:,:,labels==classNames(classIndex))- ...
        actual(:,:,labels==classNames(classIndex));
    rmse_C(classIndex) = sqrt(mean(errorSignal.^2,'all'));
    mae_C(classIndex) = mean(abs(errorSignal),'all');
end
allError = predicted-actual;
summary = table(class,rmse_C,mae_C);
summary = [summary;table("overall",sqrt(mean(allError.^2,'all')), ...
    mean(abs(allError),'all'),'VariableNames',summary.Properties.VariableNames)];
writetable(summary,fullfile(projectFolder,[outputStem '.csv']));
save(fullfile(projectFolder,[outputStem '.mat']), ...
    'summary','scenarioInfo','time','actual','predicted','duration','-v7.3');
disp(summary);
end

function input = makeInput(model,row,duration)
gateTimes = 1e9*ones(1,6);
if row.faulted_gate>0, gateTimes(row.faulted_gate) = row.fault_time_s; end
input = Simulink.SimulationInput(model);
input = input.setModelParameter('StopTime',num2str(duration,17));
input = input.setVariable('rpm0',row.rpm);
input = input.setVariable('torque0',row.torque_Nm);
input = input.setVariable('sic_rds_scale',row.rds_scale);
input = input.setVariable('sic_cooling_h',row.cooling_h);
input = input.setVariable('sic_coolant_K',row.coolant_C+273.15);
input = input.setVariable('fault_gate_times',gateTimes);
input = input.setVariable('sic_trip_temperature_C',150);
end

function setupWorker(repositoryRoot)
addpath(genpath(fullfile(repositoryRoot,'src')));
cd(fullfile(repositoryRoot,'models','simulink'));
initialize_drive_parameters;
end
