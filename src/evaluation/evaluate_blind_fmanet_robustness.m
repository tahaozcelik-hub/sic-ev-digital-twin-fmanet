function results = evaluate_blind_fmanet_robustness( ...
    trainingDatasetFile,blindDatasetFile,seeds)
%EVALUATE_BLIND_FMANET_ROBUSTNESS Frozen FMANet sensor-stress evaluation.
% The model weights are never updated. Missing sensors are represented by
% the corresponding training-mean value after normalization, matching the
% complete-modality masking used during training.

if nargin < 1
    trainingDatasetFile = 'paper_multirate_calibrated100ms_1000.mat';
end
if nargin < 2
    blindDatasetFile = 'paper_blind_multirate_calibrated100ms_400.mat';
end
if nargin < 3, seeds = [26000 26001 26002]; end

projectFolder = artifact_root();
[~,trainingStem] = fileparts(trainingDatasetFile);
[~,blindStem] = fileparts(blindDatasetFile);
data = load(fullfile(projectFolder,blindDatasetFile),'electrical','thermal', ...
    'physicsFeatures','featureNames','configuration','labels');
truth = data.labels;
conditions = ["clean";"electrical_40dB";"electrical_30dB"; ...
    "electrical_20dB";"thermal_noise_0p10C"; ...
    "thermal_noise_0p25C";"thermal_noise_0p50C"; ...
    "current_A_missing";"all_voltage_missing"; ...
    "thermal_leg_A_missing";"thermal_branch_missing"; ...
    "physics_branch_missing";"combined_30dB_0p25C"; ...
    "combined_20dB_0p50C"];

accuracy = zeros(numel(conditions),1);
balancedAccuracy = zeros(numel(conditions),1);
macroF1 = zeros(numel(conditions),1);
nll = zeros(numel(conditions),1);
brier = zeros(numel(conditions),1);
ece = zeros(numel(conditions),1);

for conditionIndex = 1:numel(conditions)
    condition = conditions(conditionIndex);
    [electrical,thermal] = perturbRawSignals(data.electrical,data.thermal, ...
        condition,314159+conditionIndex);
    diagnostics = compute_fault_diagnostic_features(electrical,thermal, ...
        data.physicsFeatures,data.featureNames,data.configuration);
    features = [data.physicsFeatures diagnostics];
    scoreSum = [];
    for seedIndex = 1:numel(seeds)
        model = load(fullfile(projectFolder,sprintf( ...
            '%s_fmanet_diagnostic_v_seed%d_model.mat',trainingStem, ...
            seeds(seedIndex))),'network','electricalMean','electricalStd', ...
            'thermalMean','thermalStd','featureMean','featureStd', ...
            'operatingColumns');
        e = permute((electrical-model.electricalMean)./ ...
            model.electricalStd,[2 1 3]);
        t = permute((thermal-model.thermalMean)./model.thermalStd,[2 1 3]);
        p = single((features-model.featureMean)./model.featureStd);
        op = p(:,model.operatingColumns);

        switch condition
            case "current_A_missing"
                e(:,1,:) = 0;
            case "all_voltage_missing"
                e(:,4:6,:) = 0;
            case "thermal_leg_A_missing"
                t(:,1,:) = 0;
            case "thermal_branch_missing"
                t(:) = 0;
            case "physics_branch_missing"
                p(:) = 0;
        end
        ds = combine(arrayDatastore(e,'IterationDimension',3), ...
            arrayDatastore(t,'IterationDimension',3),arrayDatastore(p), ...
            arrayDatastore(op));
        scores = minibatchpredict(model.network,ds,'MiniBatchSize',64);
        if isempty(scoreSum), scoreSum = double(scores); ...
        else, scoreSum = scoreSum+double(scores); end
    end
    scores = scoreSum/numel(seeds);
    prediction = scores2label(scores,categories(truth));
    [accuracy(conditionIndex),balancedAccuracy(conditionIndex), ...
        macroF1(conditionIndex),nll(conditionIndex),brier(conditionIndex), ...
        ece(conditionIndex)] = metrics(truth,prediction,scores);
end

accuracyDrop = accuracy(1)-accuracy;
results = table(conditions,accuracy,balancedAccuracy,macroF1,accuracyDrop, ...
    nll,brier,ece,'VariableNames',{'condition','accuracy', ...
    'balanced_accuracy','macro_f1','accuracy_drop','nll','brier','ece'});
writetable(results,fullfile(projectFolder, ...
    [blindStem '_fmanet_robustness.csv']));
disp(results);
end

function [electrical,thermal] = perturbRawSignals(electrical,thermal, ...
    condition,seed)
stream = RandStream('mt19937ar','Seed',seed);
snrDb = NaN;
if condition=="electrical_40dB", snrDb=40; end
if condition=="electrical_30dB" || condition=="combined_30dB_0p25C"
    snrDb=30;
end
if condition=="electrical_20dB" || condition=="combined_20dB_0p50C"
    snrDb=20;
end
if isfinite(snrDb)
    for channel = 1:size(electrical,1)
        signal = double(electrical(channel,:,:));
        signalRms = sqrt(mean(signal.^2,[2 3]));
        sigma = signalRms/(10^(snrDb/20));
        noise = sigma*randn(stream,size(signal));
        electrical(channel,:,:) = single(signal+noise);
    end
end
sigmaC = 0;
if condition=="thermal_noise_0p10C", sigmaC=.10; end
if condition=="thermal_noise_0p25C" || condition=="combined_30dB_0p25C"
    sigmaC=.25;
end
if condition=="thermal_noise_0p50C" || condition=="combined_20dB_0p50C"
    sigmaC=.50;
end
if sigmaC>0
    thermal = thermal+single(sigmaC*randn(stream,size(thermal)));
end
end

function [accuracy,balancedAccuracy,macroF1,nll,brier,ece] = ...
    metrics(truth,prediction,scores)
order = categories(truth);
matrix = confusionmat(truth,prediction,'Order',order);
recall = diag(matrix)./max(sum(matrix,2),1);
precision = diag(matrix)./max(sum(matrix,1)',1);
f1 = 2*(precision.*recall)./max(precision+recall,eps);
accuracy = sum(diag(matrix))/sum(matrix,'all');
balancedAccuracy = mean(recall);
macroF1 = mean(f1);
targets = zeros(numel(truth),numel(order));
for k = 1:numel(order), targets(:,k) = truth==order{k}; end
scores = max(min(double(scores),1-eps),eps);
nll = -mean(sum(targets.*log(scores),2));
brier = mean(sum((scores-targets).^2,2));
confidence = max(scores,[],2);
correct = prediction==truth;
edges = linspace(0,1,11);
ece = 0;
for bin = 1:10
    rows = confidence>=edges(bin) & confidence<edges(bin+1);
    if bin==10, rows = confidence>=edges(bin) & confidence<=edges(bin+1); end
    if any(rows)
        ece = ece+mean(rows)*abs(mean(correct(rows))-mean(confidence(rows)));
    end
end
end
