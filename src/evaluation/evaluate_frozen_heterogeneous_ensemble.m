function comparison = evaluate_frozen_heterogeneous_ensemble(datasetFile)
%EVALUATE_FROZEN_HETEROGENEOUS_ENSEMBLE One-shot frozen test evaluation.
if nargin < 1, datasetFile = 'paper_multirate_calibrated100ms_1000.mat'; end
projectFolder = artifact_root();
[~,datasetStem] = fileparts(datasetFile);
selection = load(fullfile(projectFolder, ...
    [datasetStem '_heterogeneous_validation_selection.mat']), ...
    'selectedFmanetWeight');
reference = load(fullfile(projectFolder, ...
    [datasetStem '_statistical_results.mat']),'truth','meanScores');
model = load(fullfile(projectFolder,sprintf( ...
    '%s_fmanet_targeted_loss_v_seed26000_model.mat',datasetStem)), ...
    'network','electricalMean','electricalStd','thermalMean','thermalStd', ...
    'featureMean','featureStd','operatingColumns');
data = load(fullfile(projectFolder,datasetFile),'electrical','thermal', ...
    'physicsFeatures','labels','split');
mask = data.split=="test";
truth = data.labels(mask);
if ~isequal(truth,reference.truth)
    error('FMANet:TestOrderMismatch','Reference and FMANet test order differs.');
end
electrical = permute((data.electrical(:,:,mask)-model.electricalMean)./ ...
    model.electricalStd,[2 1 3]);
thermal = permute((data.thermal(:,:,mask)-model.thermalMean)./ ...
    model.thermalStd,[2 1 3]);
features = single((data.physicsFeatures(mask,:)-model.featureMean)./ ...
    model.featureStd);
operating = features(:,model.operatingColumns);
datastore = combine(arrayDatastore(electrical,'IterationDimension',3), ...
    arrayDatastore(thermal,'IterationDimension',3),arrayDatastore(features), ...
    arrayDatastore(operating));
fmanetScores = double(minibatchpredict(model.network,datastore, ...
    'MiniBatchSize',64));
referenceScores = double(reference.meanScores);
weight = selection.selectedFmanetWeight;
heterogeneousScores = (1-weight)*referenceScores+weight*fmanetScores;

method = ["Reference fusion ensemble";"FMANet targeted"; ...
    "Frozen heterogeneous ensemble"];
scoreSets = {referenceScores,fmanetScores,heterogeneousScores};
accuracy = zeros(3,1); balancedAccuracy = zeros(3,1);
macroF1 = zeros(3,1); nll = zeros(3,1); brier = zeros(3,1);
ece = zeros(3,1); predictions = cell(3,1);
for methodIndex = 1:3
    predictions{methodIndex} = scores2label(scoreSets{methodIndex}, ...
        categories(truth));
    [accuracy(methodIndex),balancedAccuracy(methodIndex), ...
        macroF1(methodIndex),nll(methodIndex),brier(methodIndex), ...
        ece(methodIndex)] = metrics(truth,predictions{methodIndex}, ...
        scoreSets{methodIndex});
end
comparison = table(method,accuracy,balancedAccuracy,macroF1,nll,brier,ece, ...
    'VariableNames',{'method','accuracy','balanced_accuracy','macro_f1', ...
    'nll','brier','ece'});
[ciLow,ciHigh] = bootstrapAccuracyCI(truth,predictions{3},5000);
mcnemarP = exactMcNemar(truth,predictions{3},predictions{1});
perClass = classMetrics(truth,predictions{3});
writetable(comparison,fullfile(projectFolder, ...
    [datasetStem '_frozen_heterogeneous_test_comparison.csv']));
writetable(perClass,fullfile(projectFolder, ...
    [datasetStem '_frozen_heterogeneous_test_per_class.csv']));
save(fullfile(projectFolder, ...
    [datasetStem '_frozen_heterogeneous_test_results.mat']), ...
    'comparison','perClass','truth','predictions','referenceScores', ...
    'fmanetScores','heterogeneousScores','weight','ciLow','ciHigh', ...
    'mcnemarP','-v7.3');
disp(comparison); disp(perClass);
fprintf('Frozen heterogeneous 95%% CI: [%.4f, %.4f]\n',ciLow,ciHigh);
fprintf('Exact McNemar p vs reference ensemble: %.8f\n',mcnemarP);
end

function [accuracy,balancedAccuracy,macroF1,nll,brier,ece] = ...
    metrics(truth,prediction,scores)
order = categories(truth);
matrix = confusionmat(truth,prediction,'Order',order);
recall = diag(matrix)./max(sum(matrix,2),1);
precision = diag(matrix)./max(sum(matrix,1)',1);
f1 = 2*(precision.*recall)./max(precision+recall,eps);
accuracy = sum(diag(matrix))/sum(matrix,'all');
balancedAccuracy = mean(recall); macroF1 = mean(f1);
targets = zeros(numel(truth),numel(order));
for classIndex = 1:numel(order), targets(:,classIndex) = truth==order{classIndex}; end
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
order = categories(truth);
matrix = confusionmat(truth,prediction,'Order',order);
recall = diag(matrix)./max(sum(matrix,2),1);
precision = diag(matrix)./max(sum(matrix,1)',1);
f1 = 2*(precision.*recall)./max(precision+recall,eps);
perClass = table(string(order),precision,recall,f1,sum(matrix,2), ...
    'VariableNames',{'class','precision','recall','f1','support'});
end

function [lower,upper] = bootstrapAccuracyCI(truth,prediction,repetitions)
stream = RandStream('mt19937ar','Seed',26000);
values = zeros(repetitions,1); numberOfObservations = numel(truth);
for repetition = 1:repetitions
    indices = randi(stream,numberOfObservations,numberOfObservations,1);
    values(repetition) = mean(truth(indices)==prediction(indices));
end
bounds = prctile(values,[2.5 97.5]); lower = bounds(1); upper = bounds(2);
end

function p = exactMcNemar(truth,predictionA,predictionB)
aCorrect = predictionA==truth; bCorrect = predictionB==truth;
aOnly = sum(aCorrect & ~bCorrect); bOnly = sum(~aCorrect & bCorrect);
discordant = aOnly+bOnly;
if discordant==0, p = 1; ...
else, p = min(1,2*binocdf(min(aOnly,bOnly),discordant,0.5)); end
end
