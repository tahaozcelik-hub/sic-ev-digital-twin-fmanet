function results = evaluate_reference_fusion_on_split(datasetFile,seeds,splitName)
%EVALUATE_REFERENCE_FUSION_ON_SPLIT Evaluate frozen baseline without retraining.
if nargin < 1, datasetFile = 'paper_multirate_calibrated100ms_1000.mat'; end
if nargin < 2, seeds = [14900 14901 14902]; end
if nargin < 3, splitName = "validation"; end
splitName = string(validatestring(splitName,{'validation','test'}));
projectFolder = artifact_root();
[~,datasetStem] = fileparts(datasetFile);
data = load(fullfile(projectFolder,datasetFile),'electrical','thermal', ...
    'physicsFeatures','labels','split');
mask = data.split==splitName;
truth = data.labels(mask);
scoreSum = [];
individualAccuracy = zeros(numel(seeds),1);
individualMacroF1 = zeros(numel(seeds),1);
for seedIndex = 1:numel(seeds)
    model = load(fullfile(projectFolder,sprintf( ...
        '%s_fusion_seed%d_model.mat',datasetStem,seeds(seedIndex))), ...
        'network','electricalMean','electricalStd','thermalMean', ...
        'thermalStd','featureMean','featureStd');
    electrical = permute((data.electrical(:,:,mask)-model.electricalMean)./ ...
        model.electricalStd,[2 1 3]);
    thermal = permute((data.thermal(:,:,mask)-model.thermalMean)./ ...
        model.thermalStd,[2 1 3]);
    features = single((data.physicsFeatures(mask,:)-model.featureMean)./ ...
        model.featureStd);
    datastore = combine( ...
        arrayDatastore(electrical,'IterationDimension',3), ...
        arrayDatastore(thermal,'IterationDimension',3), ...
        arrayDatastore(features));
    scores = minibatchpredict(model.network,datastore,'MiniBatchSize',64);
    prediction = scores2label(scores,categories(truth));
    [individualAccuracy(seedIndex),individualMacroF1(seedIndex)] = ...
        metrics(truth,prediction);
    if isempty(scoreSum), scoreSum = double(scores); ...
    else, scoreSum = scoreSum+double(scores); end
end
ensembleScores = scoreSum/numel(seeds);
ensemblePrediction = scores2label(ensembleScores,categories(truth));
[ensembleAccuracy,ensembleMacroF1] = metrics(truth,ensemblePrediction);
results = table(mean(individualAccuracy),std(individualAccuracy), ...
    mean(individualMacroF1),std(individualMacroF1),ensembleAccuracy, ...
    ensembleMacroF1,'VariableNames',{'mean_accuracy','std_accuracy', ...
    'mean_macro_f1','std_macro_f1','ensemble_accuracy','ensemble_macro_f1'});
disp(results);
writetable(results,fullfile(projectFolder,sprintf( ...
    '%s_reference_fusion_%s_results.csv',datasetStem,splitName)));
save(fullfile(projectFolder,sprintf('%s_reference_fusion_%s_results.mat', ...
    datasetStem,splitName)),'results','truth','ensemblePrediction', ...
    'ensembleScores','individualAccuracy','individualMacroF1','-v7.3');
end

function [accuracy,macroF1] = metrics(truth,prediction)
matrix = confusionmat(truth,prediction,'Order',categories(truth));
recall = diag(matrix)./max(sum(matrix,2),1);
precision = diag(matrix)./max(sum(matrix,1)',1);
f1 = 2*(precision.*recall)./max(precision+recall,eps);
accuracy = sum(diag(matrix))/sum(matrix,'all');
macroF1 = mean(f1);
end
