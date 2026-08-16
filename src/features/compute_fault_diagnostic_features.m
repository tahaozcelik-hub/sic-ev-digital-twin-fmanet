function [diagnostics,names] = compute_fault_diagnostic_features( ...
    electrical,thermal,physicsFeatures,featureNames,configuration)
%COMPUTE_FAULT_DIAGNOSTIC_FEATURES Measurable physics-normalized indicators.
% Inputs are scenario arrays before normalization. No fault parameters or
% labels are used. Output rows correspond to scenarios.
numberOfScenarios = size(electrical,3);
diagnostics = zeros(numberOfScenarios,18);
names = ["ron_proxy_A","ron_proxy_B","ron_proxy_C","ron_proxy_mean", ...
    "ron_proxy_cv","switch_proxy_A","switch_proxy_B","switch_proxy_C", ...
    "switch_proxy_mean","current_zero_sequence_ratio", ...
    "current_vector_ripple","voltage_zero_sequence_ratio", ...
    "three_phase_power_factor","instantaneous_power_ripple", ...
    "mean_current_crest_factor","junction_phase_spread", ...
    "mean_thermal_slope","thermal_slope_spread"];
featureNames = string(featureNames);
lossNames = ["A_S1_mean_loss_W","A_S2_mean_loss_W", ...
    "B_S1_mean_loss_W","B_S2_mean_loss_W", ...
    "C_S1_mean_loss_W","C_S2_mean_loss_W"];
energyNames = ["A_S1_energy_J","A_S2_energy_J", ...
    "B_S1_energy_J","B_S2_energy_J", ...
    "C_S1_energy_J","C_S2_energy_J"];
lossColumns = locate(featureNames,lossNames);
energyColumns = locate(featureNames,energyNames);
duration = configuration.electricalDuration;
thermalDuration = configuration.thermalDuration;
for scenario = 1:numberOfScenarios
    waveform = double(electrical(:,:,scenario));
    current = waveform(1:3,:);
    voltage = waveform(4:6,:);
    currentRms = sqrt(mean(current.^2,2))';
    legLoss = sum(reshape(physicsFeatures(scenario,lossColumns),2,3),1);
    switchingPower = sum(reshape( ...
        physicsFeatures(scenario,energyColumns),2,3),1)/duration;
    ronProxy = legLoss./max(currentRms.^2,1e-6);
    switchingProxy = switchingPower./max(currentRms.^2,1e-6);
    currentZero = mean(current,1);
    voltageZero = mean(voltage,1);
    currentScale = sqrt(mean(current.^2,'all'))+eps;
    voltageScale = sqrt(mean(voltage.^2,'all'))+eps;
    alphaCurrent = (2/3)*(current(1,:)-0.5*current(2,:)-0.5*current(3,:));
    betaCurrent = (2/3)*(sqrt(3)/2)*(current(2,:)-current(3,:));
    currentMagnitude = hypot(alphaCurrent,betaCurrent);
    instantaneousPower = sum(current.*voltage,1);
    apparentPower = sqrt(sum(currentRms.^2))* ...
        sqrt(sum(mean(voltage.^2,2)));
    powerFactor = abs(mean(instantaneousPower))/(apparentPower+eps);
    crestFactor = max(abs(current),[],2)./max(currentRms',eps);
    temperature = double(thermal(:,:,scenario));
    slopes = (temperature(:,end)-temperature(:,1))/thermalDuration;
    diagnostics(scenario,:) = [ronProxy mean(ronProxy), ...
        std(ronProxy)/(abs(mean(ronProxy))+eps),switchingProxy, ...
        mean(switchingProxy),sqrt(mean(currentZero.^2))/currentScale, ...
        std(currentMagnitude)/(mean(currentMagnitude)+eps), ...
        sqrt(mean(voltageZero.^2))/voltageScale,powerFactor, ...
        std(instantaneousPower)/(abs(mean(instantaneousPower))+eps), ...
        mean(crestFactor),std(mean(temperature,2)),mean(slopes),std(slopes)];
end
diagnostics = single(diagnostics);
end

function columns = locate(featureNames,requestedNames)
[found,columns] = ismember(requestedNames,featureNames);
if ~all(found)
    error('DiagnosticFeatures:MissingInput','Missing features: %s', ...
        strjoin(requestedNames(~found),', '));
end
end
