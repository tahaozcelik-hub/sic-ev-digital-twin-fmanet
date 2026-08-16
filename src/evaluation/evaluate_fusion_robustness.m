function robustness = evaluate_fusion_robustness(datasetFile,seeds)
%EVALUATE_FUSION_ROBUSTNESS Test-only noise and sensor-loss stress tests.
if nargin < 1, datasetFile = 'paper_multirate_calibrated_399.mat'; end
if nargin < 2, seeds = [14900 14901 14902]; end
projectFolder = artifact_root();
[~,datasetStem] = fileparts(datasetFile);
data = load(fullfile(projectFolder,datasetFile),'electrical','thermal', ...
    'physicsFeatures','labels','split');
testMask = data.split=="test";
truth = data.labels(testMask);
electrical = data.electrical(:,:,testMask);
thermal = data.thermal(:,:,testMask);
features = data.physicsFeatures(testMask,:);

condition = ["clean","electrical_40dB","electrical_30dB", ...
    "electrical_20dB","thermal_noise_0p10C","thermal_noise_0p25C", ...
    "thermal_noise_0p50C","current_A_missing","all_voltage_missing", ...
    "thermal_leg_A_missing","thermal_branch_missing", ...
    "physics_branch_missing","combined_20dB_0p50C"]';
accuracy = zeros(size(condition));
balancedAccuracy = zeros(size(condition));
macroF1 = zeros(size(condition));
for conditionIndex = 1:numel(condition)
    scoreSum = [];
    for seedIndex = 1:numel(seeds)
        modelFile = fullfile(projectFolder,sprintf( ...
            '%s_fusion_seed%d_model.mat',datasetStem,seeds(seedIndex)));
        model = load(modelFile,'network','electricalMean','electricalStd', ...
            'thermalMean','thermalStd','featureMean','featureStd');
        [e,t,p] = perturb(condition(conditionIndex),electrical,thermal, ...
            features,14900+conditionIndex);
        e = (e-model.electricalMean)./model.electricalStd;
        t = (t-model.thermalMean)./model.thermalStd;
        p = single((p-model.featureMean)./model.featureStd);
        if condition(conditionIndex)=="current_A_missing", e(1,:,:) = 0; end
        if condition(conditionIndex)=="all_voltage_missing", e(4:6,:,:) = 0; end
        if condition(conditionIndex)=="thermal_leg_A_missing", t(1,:,:) = 0; end
        if condition(conditionIndex)=="thermal_branch_missing", t(:) = 0; end
        if condition(conditionIndex)=="physics_branch_missing", p(:) = 0; end
        datastore = combine( ...
            arrayDatastore(permute(e,[2 1 3]),'IterationDimension',3), ...
            arrayDatastore(permute(t,[2 1 3]),'IterationDimension',3), ...
            arrayDatastore(p));
        scores = minibatchpredict(model.network,datastore,'MiniBatchSize',64);
        if isempty(scoreSum), scoreSum = double(scores); ...
        else, scoreSum = scoreSum+double(scores); end
    end
    prediction = scores2label(scoreSum/numel(seeds),categories(truth));
    [accuracy(conditionIndex),balancedAccuracy(conditionIndex), ...
        macroF1(conditionIndex)] = metrics(truth,prediction);
end
accuracyDrop = accuracy(1)-accuracy;
robustness = table(condition,accuracy,balancedAccuracy,macroF1,accuracyDrop, ...
    'VariableNames',{'condition','accuracy','balanced_accuracy','macro_f1', ...
    'accuracy_drop'});
writetable(robustness,fullfile(projectFolder, ...
    [datasetStem '_robustness.csv']));
disp(robustness);
end

function [electrical,thermal,features] = perturb(condition,electrical, ...
    thermal,features,seed)
stream = RandStream('mt19937ar','Seed',seed);
switch condition
    case {"electrical_40dB","electrical_30dB","electrical_20dB"}
        snrDb = sscanf(char(condition),'electrical_%ddB');
        electrical = addNoise(electrical,snrDb,stream);
    case "thermal_noise_0p10C"
        thermal = thermal+single(0.10*randn(stream,size(thermal)));
    case "thermal_noise_0p25C"
        thermal = thermal+single(0.25*randn(stream,size(thermal)));
    case "thermal_noise_0p50C"
        thermal = thermal+single(0.50*randn(stream,size(thermal)));
    case "combined_20dB_0p50C"
        electrical = addNoise(electrical,20,stream);
        thermal = thermal+single(0.50*randn(stream,size(thermal)));
end
end

function noisy = addNoise(signal,snrDb,stream)
signalRms = sqrt(mean(double(signal).^2,2));
noiseStd = signalRms/(10^(snrDb/20));
noisy = signal+single(noiseStd.*randn(stream,size(signal)));
end

function [accuracy,balancedAccuracy,macroF1] = metrics(truth,prediction)
matrix = confusionmat(truth,prediction,'Order',categories(truth));
recall = diag(matrix)./max(sum(matrix,2),1);
precision = diag(matrix)./max(sum(matrix,1)',1);
f1 = 2*(precision.*recall)./max(precision+recall,eps);
accuracy = sum(diag(matrix))/sum(matrix,'all');
balancedAccuracy = mean(recall);
macroF1 = mean(f1);
end
