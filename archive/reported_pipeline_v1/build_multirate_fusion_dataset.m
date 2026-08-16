function data = build_multirate_fusion_dataset(cnnFile,classicalFile,outputFile, ...
    thermalDuration)
%BUILD_MULTIRATE_FUSION_DATASET Physics-guided scenario-level fusion data.
% Combines a 9 ms electrical waveform, a 1 s reduced-order Foster thermal
% response, and model-based measurable/estimable features. Scenarios whose
% operating points differ between source datasets are excluded.

if nargin < 1, cnnFile = 'paper_cnn_400.mat'; end
if nargin < 2, classicalFile = 'paper_classical_400.csv'; end
if nargin < 3, outputFile = 'paper_multirate_fusion_399.mat'; end
if nargin < 4, thermalDuration = 0.1; end
projectFolder = fileparts(mfilename('fullpath'));
cnn = load(fullfile(projectFolder,cnnFile), ...
    'X','windowInfo','scenarioInfo','channelNames','configuration');
classic = readtable(fullfile(projectFolder,classicalFile),'TextType','string');

[found,classicalRows] = ismember(cnn.scenarioInfo.scenario_id,classic.scenario_id);
matched = found;
matched(found) = cnn.scenarioInfo.fault_class(found)==classic.fault_class(classicalRows(found));
matched(found) = matched(found) & ...
    abs(cnn.scenarioInfo.rpm(found)-classic.rpm(classicalRows(found)))<1e-6 & ...
    abs(cnn.scenarioInfo.torque_Nm(found)-classic.torque_Nm(classicalRows(found)))<1e-6;
excludedScenarioIds = cnn.scenarioInfo.scenario_id(~matched);
if ~isempty(excludedScenarioIds)
    fprintf('Excluded mismatched scenario IDs: %s\n',mat2str(excludedScenarioIds'));
end
fusionScenarioInfo = cnn.scenarioInfo(matched,:);
classicalRows = classicalRows(matched);
numberOfScenarios = height(fusionScenarioInfo);

electricalChannelNames = cnn.channelNames(1:8);
electrical = reconstructScenarios(cnn.X(1:8,:,:),cnn.windowInfo, ...
    fusionScenarioInfo.scenario_id,cnn.configuration);
electricalSamples = size(electrical,2);

thermalTime = linspace(0,thermalDuration,201);
thermal = zeros(3,numel(thermalTime),numberOfScenarios,'single');
calibrationFile = fullfile(projectFolder,'paper_thermal_calibration.mat');
if isfile(calibrationFile)
    calibrated = load(calibrationFile,'calibrationCoefficients');
    calibration = calibrated.calibrationCoefficients;
else
    calibration = ones(3,1);
    warning('Thermal calibration not found; using uncalibrated coefficients.');
end
classicFeatureNames = ["max_temperature_C","temperature_rise_C", ...
    "temperature_slope_Cps","A_final_temperature_C", ...
    "B_final_temperature_C","C_final_temperature_C", ...
    "A_S1_energy_J","A_S2_energy_J","B_S1_energy_J","B_S2_energy_J", ...
    "C_S1_energy_J","C_S2_energy_J","A_S1_mean_loss_W", ...
    "A_S2_mean_loss_W","B_S1_mean_loss_W","B_S2_mean_loss_W", ...
    "C_S1_mean_loss_W","C_S2_mean_loss_W", ...
    "energy_phase_imbalance","loss_phase_imbalance"];
featureNames = classicFeatureNames(:);
physicsFeatures = classic{classicalRows,cellstr(classicFeatureNames)};

Rth = [.006 .012 .020 .032];
tau = [1e-4 2e-3 .03 .5];
stopTime = cnn.configuration.stopTime;
for scenario = 1:numberOfScenarios
    row = classicalRows(scenario);
    switchingEnergy = [classic.A_S1_energy_J(row)+classic.A_S2_energy_J(row), ...
        classic.B_S1_energy_J(row)+classic.B_S2_energy_J(row), ...
        classic.C_S1_energy_J(row)+classic.C_S2_energy_J(row)];
    conductionPower = [classic.A_S1_mean_loss_W(row)+classic.A_S2_mean_loss_W(row), ...
        classic.B_S1_mean_loss_W(row)+classic.B_S2_mean_loss_W(row), ...
        classic.C_S1_mean_loss_W(row)+classic.C_S2_mean_loss_W(row)];
    % Mean per-switch loss drives the representative half-bridge junction
    % temperature; summing both paths overestimates the temperature rise.
    legPower = max(0,(conductionPower+switchingEnergy/stopTime)/2);
    convectionResistance = 1/(classic.cooling_h(row)*0.01);
    initialTemperature = classic{row,{'A_final_temperature_C', ...
        'B_final_temperature_C','C_final_temperature_C'}};
    coolantTemperature = classic.coolant_C(row);
    fosterResponse = zeros(size(thermalTime));
    for branch = 1:numel(Rth)
        fosterResponse = fosterResponse+Rth(branch)*(1-exp(-thermalTime/tau(branch)));
    end
    convectionResponse = convectionResistance*(1-exp(-thermalTime/0.25));
    coolantWarmup = 1-exp(-thermalTime/0.5);
    stream = RandStream('mt19937ar','Seed',25000+fusionScenarioInfo.scenario_id(scenario));
    for leg = 1:3
        temperature = initialTemperature(leg) + ...
            calibration(1)*(coolantTemperature-initialTemperature(leg))*coolantWarmup + ...
            calibration(2)*legPower(leg)*fosterResponse + ...
            calibration(3)*legPower(leg)*convectionResponse;
        temperature = temperature+0.08*randn(stream,1,numel(thermalTime));
        thermal(leg,:,scenario) = single(temperature);
    end
end

electricalStatistics = extractElectricalStatistics(electrical);
statisticsNames = ["ia_rms","ib_rms","ic_rms","ia_peak_to_peak", ...
    "ib_peak_to_peak","ic_peak_to_peak","current_rms_imbalance", ...
    "va_rms","vb_rms","vc_rms","va_peak_to_peak","vb_peak_to_peak", ...
    "vc_peak_to_peak","speed_mean","speed_std","torque_mean","torque_std"];
physicsFeatures = [physicsFeatures electricalStatistics ...
    fusionScenarioInfo.rpm fusionScenarioInfo.torque_Nm];
featureNames = [featureNames;statisticsNames(:);"speed_command_rpm";"load_command_Nm"];

labels = categorical(fusionScenarioInfo.fault_class);
split = fusionScenarioInfo.split;
configuration = struct('electricalSamples',electricalSamples, ...
    'electricalSampleRate',cnn.configuration.sampleRate, ...
    'electricalDuration',(electricalSamples-1)/cnn.configuration.sampleRate, ...
    'thermalSamples',numel(thermalTime),'thermalDuration',thermalTime(end), ...
    'thermalTime',thermalTime,'excludedScenarioIds',excludedScenarioIds);
save(fullfile(projectFolder,outputFile),'electrical','thermal','physicsFeatures', ...
    'labels','split','fusionScenarioInfo','electricalChannelNames', ...
    'featureNames','configuration','-v7.3');
data = struct('electrical',electrical,'thermal',thermal, ...
    'physicsFeatures',physicsFeatures,'labels',labels,'split',split, ...
    'scenarioInfo',fusionScenarioInfo,'configuration',configuration);
fprintf('Saved %d matched scenarios: electrical %s, thermal %s, features %s.\n', ...
    numberOfScenarios,mat2str(size(electrical)),mat2str(size(thermal)), ...
    mat2str(size(physicsFeatures)));
end

function scenarios = reconstructScenarios(X,windowInfo,scenarioIds,configuration)
windowSamples = size(X,2);
stepSamples = max(1,round((windowSamples-1)*(1-configuration.overlap)));
windowsPerScenario = configuration.windowsPerScenario;
totalSamples = windowSamples+(windowsPerScenario-1)*stepSamples;
scenarios = zeros(size(X,1),totalSamples,numel(scenarioIds),'single');
for scenario = 1:numel(scenarioIds)
    rows = find(windowInfo.scenario_id==scenarioIds(scenario));
    [~,order] = sort(windowInfo.window_number(rows));
    rows = rows(order);
    accumulator = zeros(size(X,1),totalSamples);
    count = zeros(1,totalSamples);
    for window = 1:numel(rows)
        indices = (window-1)*stepSamples+(1:windowSamples);
        accumulator(:,indices) = accumulator(:,indices)+double(X(:,:,rows(window)));
        count(indices) = count(indices)+1;
    end
    scenarios(:,:,scenario) = single(accumulator./count);
end
end

function statistics = extractElectricalStatistics(electrical)
numberOfScenarios = size(electrical,3);
statistics = zeros(numberOfScenarios,17);
for scenario = 1:numberOfScenarios
    signal = double(electrical(:,:,scenario));
    currentRms = sqrt(mean(signal(1:3,:).^2,2))';
    currentPeakToPeak = (max(signal(1:3,:),[],2)-min(signal(1:3,:),[],2))';
    currentImbalance = std(currentRms)/(mean(currentRms)+eps);
    voltageRms = sqrt(mean(signal(4:6,:).^2,2))';
    voltagePeakToPeak = (max(signal(4:6,:),[],2)-min(signal(4:6,:),[],2))';
    speedStats = [mean(signal(7,:)) std(signal(7,:))];
    torqueStats = [mean(signal(8,:)) std(signal(8,:))];
    statistics(scenario,:) = [currentRms currentPeakToPeak currentImbalance, ...
        voltageRms voltagePeakToPeak speedStats torqueStats];
end
end
