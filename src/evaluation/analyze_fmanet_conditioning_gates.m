function summary = analyze_fmanet_conditioning_gates(datasetFile,seeds,splitName)
%ANALYZE_FMANET_CONDITIONING_GATES Class-wise operating-point gate values.
if nargin < 1, datasetFile = 'paper_multirate_calibrated100ms_1000.mat'; end
if nargin < 2, seeds = [26000 26001 26002]; end
if nargin < 3, splitName = "test"; end
projectFolder = artifact_root();
[~,datasetStem] = fileparts(datasetFile);
data = load(fullfile(projectFolder,datasetFile),'electrical','thermal', ...
    'physicsFeatures','featureNames','configuration','labels','split');
mask = data.split==splitName; labels = data.labels(mask);
diagnostics = compute_fault_diagnostic_features(data.electrical,data.thermal, ...
    data.physicsFeatures,data.featureNames,data.configuration);
rawFeatures = [data.physicsFeatures diagnostics];
gateSum = zeros(numel(labels),3);
for seedIndex = 1:numel(seeds)
    model = load(fullfile(projectFolder,sprintf( ...
        '%s_fmanet_diagnostic_v_seed%d_model.mat',datasetStem,seeds(seedIndex))), ...
        'network','electricalMean','electricalStd','thermalMean','thermalStd', ...
        'featureMean','featureStd','operatingColumns');
    electrical = permute((data.electrical(:,:,mask)-model.electricalMean)./ ...
        model.electricalStd,[2 1 3]);
    thermal = permute((data.thermal(:,:,mask)-model.thermalMean)./ ...
        model.thermalStd,[2 1 3]);
    features = single((rawFeatures(mask,:)-model.featureMean)./model.featureStd);
    operating = features(:,model.operatingColumns);
    datastore = combine(arrayDatastore(electrical,'IterationDimension',3), ...
        arrayDatastore(thermal,'IterationDimension',3), ...
        arrayDatastore(features),arrayDatastore(operating));
    [eGate,tGate,pGate] = minibatchpredict(model.network,datastore, ...
        'MiniBatchSize',64,'Outputs',{'e_gate','t_gate','p_gate'});
    gateSum = gateSum+[observationMean(eGate,numel(labels)), ...
        observationMean(tGate,numel(labels)), ...
        observationMean(pGate,numel(labels))];
end
gateMean = gateSum/numel(seeds);
scenarioGates = table(labels,gateMean(:,1),gateMean(:,2),gateMean(:,3), ...
    'VariableNames',{'class','electrical_gate','thermal_gate','physics_gate'});
summary = groupsummary(scenarioGates,'class',{'mean','std'}, ...
    {'electrical_gate','thermal_gate','physics_gate'});
writetable(scenarioGates,fullfile(projectFolder,sprintf( ...
    '%s_fmanet_%s_scenario_gates.csv',datasetStem,splitName)));
writetable(summary,fullfile(projectFolder,sprintf( ...
    '%s_fmanet_%s_gate_summary.csv',datasetStem,splitName)));
disp(summary);
end

function values = observationMean(gate,numberOfObservations)
gate = double(gate);
if size(gate,1)==numberOfObservations
    values = mean(gate,2);
elseif size(gate,2)==numberOfObservations
    values = mean(gate,1)';
else
    error('FMANet:GateShape','Unexpected gate output size %s.', ...
        mat2str(size(gate)));
end
end
