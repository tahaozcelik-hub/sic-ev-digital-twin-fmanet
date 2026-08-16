function comparison = evaluate_blind_fmanet_study( ...
    trainingDatasetFile,blindDatasetFile,seeds)
%EVALUATE_BLIND_FMANET_STUDY Frozen reference vs FMANet on unseen scenarios.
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
diagnostics = compute_fault_diagnostic_features(data.electrical,data.thermal, ...
    data.physicsFeatures,data.featureNames,data.configuration);
diagnosticFeatures = [data.physicsFeatures diagnostics];
referenceScoreSum = [];
fmanetScoreSum = [];
referenceSeeds = [14900 14901 14902];
for seedIndex = 1:numel(referenceSeeds)
    model = load(fullfile(projectFolder,sprintf( ...
        '%s_fusion_seed%d_model.mat',trainingStem,referenceSeeds(seedIndex))), ...
        'network','electricalMean','electricalStd','thermalMean','thermalStd', ...
        'featureMean','featureStd');
    datastore = referenceDatastore(data,model);
    scores = minibatchpredict(model.network,datastore,'MiniBatchSize',64);
    if isempty(referenceScoreSum), referenceScoreSum = double(scores); ...
    else, referenceScoreSum = referenceScoreSum+double(scores); end
end
for seedIndex = 1:numel(seeds)
    model = load(fullfile(projectFolder,sprintf( ...
        '%s_fmanet_diagnostic_v_seed%d_model.mat',trainingStem,seeds(seedIndex))), ...
        'network','electricalMean','electricalStd','thermalMean','thermalStd', ...
        'featureMean','featureStd','operatingColumns');
    datastore = fmanetDatastore(data,diagnosticFeatures,model);
    scores = minibatchpredict(model.network,datastore,'MiniBatchSize',64);
    if isempty(fmanetScoreSum), fmanetScoreSum = double(scores); ...
    else, fmanetScoreSum = fmanetScoreSum+double(scores); end
end
referenceScores = referenceScoreSum/numel(referenceSeeds);
fmanetScores = fmanetScoreSum/numel(seeds);
method = ["Reference fusion ensemble";"Diagnostic FMANet ensemble"];
scoreSets = {referenceScores,fmanetScores};
accuracy = zeros(2,1); balancedAccuracy = zeros(2,1);
macroF1 = zeros(2,1); nll = zeros(2,1); brier = zeros(2,1);
ece = zeros(2,1); predictions = cell(2,1);
for methodIndex = 1:2
    predictions{methodIndex} = scores2label(scoreSets{methodIndex}, ...
        categories(truth));
    [accuracy(methodIndex),balancedAccuracy(methodIndex),macroF1(methodIndex), ...
        nll(methodIndex),brier(methodIndex),ece(methodIndex)] = metrics( ...
        truth,predictions{methodIndex},scoreSets{methodIndex});
end
comparison = table(method,accuracy,balancedAccuracy,macroF1,nll,brier,ece, ...
    'VariableNames',{'method','accuracy','balanced_accuracy','macro_f1', ...
    'nll','brier','ece'});
perClass = classMetrics(truth,predictions{2});
[ciLow,ciHigh] = bootstrapAccuracyCI(truth,predictions{2},5000);
mcnemarP = exactMcNemar(truth,predictions{2},predictions{1});
writetable(comparison,fullfile(projectFolder, ...
    [blindStem '_frozen_model_comparison.csv']));
writetable(perClass,fullfile(projectFolder, ...
    [blindStem '_fmanet_per_class.csv']));
save(fullfile(projectFolder,[blindStem '_frozen_evaluation.mat']), ...
    'comparison','perClass','truth','predictions','referenceScores', ...
    'fmanetScores','ciLow','ciHigh','mcnemarP','-v7.3');
disp(comparison); disp(perClass);
fprintf('Blind FMANet 95%% CI: [%.4f, %.4f]\n',ciLow,ciHigh);
fprintf('Blind exact McNemar p: %.8f\n',mcnemarP);
end

function datastore = referenceDatastore(data,model)
electrical = permute((data.electrical-model.electricalMean)./ ...
    model.electricalStd,[2 1 3]);
thermal = permute((data.thermal-model.thermalMean)./model.thermalStd,[2 1 3]);
features = single((data.physicsFeatures-model.featureMean)./model.featureStd);
datastore = combine(arrayDatastore(electrical,'IterationDimension',3), ...
    arrayDatastore(thermal,'IterationDimension',3),arrayDatastore(features));
end

function datastore = fmanetDatastore(data,diagnosticFeatures,model)
electrical = permute((data.electrical-model.electricalMean)./ ...
    model.electricalStd,[2 1 3]);
thermal = permute((data.thermal-model.thermalMean)./model.thermalStd,[2 1 3]);
features = single((diagnosticFeatures-model.featureMean)./model.featureStd);
operating = features(:,model.operatingColumns);
datastore = combine(arrayDatastore(electrical,'IterationDimension',3), ...
    arrayDatastore(thermal,'IterationDimension',3),arrayDatastore(features), ...
    arrayDatastore(operating));
end

function [accuracy,balancedAccuracy,macroF1,nll,brier,ece] = ...
    metrics(truth,prediction,scores)
order = categories(truth); matrix = confusionmat(truth,prediction,'Order',order);
recall = diag(matrix)./max(sum(matrix,2),1);
precision = diag(matrix)./max(sum(matrix,1)',1);
f1 = 2*(precision.*recall)./max(precision+recall,eps);
accuracy = sum(diag(matrix))/sum(matrix,'all');
balancedAccuracy = mean(recall); macroF1 = mean(f1);
targets = zeros(numel(truth),numel(order));
for k = 1:numel(order), targets(:,k) = truth==order{k}; end
scores = max(min(double(scores),1-eps),eps);
nll = -mean(sum(targets.*log(scores),2));
brier = mean(sum((scores-targets).^2,2));
confidence = max(scores,[],2); correct = prediction==truth;
edges = linspace(0,1,11); ece = 0;
for bin = 1:10
    rows = confidence>=edges(bin) & confidence<edges(bin+1);
    if bin==10, rows = confidence>=edges(bin) & confidence<=edges(bin+1); end
    if any(rows), ece = ece+mean(rows)* ...
            abs(mean(correct(rows))-mean(confidence(rows))); end
end
end

function perClass = classMetrics(truth,prediction)
order = categories(truth); matrix = confusionmat(truth,prediction,'Order',order);
recall = diag(matrix)./max(sum(matrix,2),1);
precision = diag(matrix)./max(sum(matrix,1)',1);
f1 = 2*(precision.*recall)./max(precision+recall,eps);
perClass = table(string(order),precision,recall,f1,sum(matrix,2), ...
    'VariableNames',{'class','precision','recall','f1','support'});
end

function [lower,upper] = bootstrapAccuracyCI(truth,prediction,repetitions)
stream = RandStream('mt19937ar','Seed',314159); n = numel(truth);
values = zeros(repetitions,1);
for k = 1:repetitions
    rows = randi(stream,n,n,1); values(k) = mean(truth(rows)==prediction(rows));
end
bounds = prctile(values,[2.5 97.5]); lower = bounds(1); upper = bounds(2);
end

function p = exactMcNemar(truth,predictionA,predictionB)
a = predictionA==truth; b = predictionB==truth;
nA = sum(a & ~b); nB = sum(~a & b); n = nA+nB;
if n==0, p = 1; else, p = min(1,2*binocdf(min(nA,nB),n,0.5)); end
end
