function results = evaluate_fmanet_variant_ensemble( ...
    datasetFile,variant,seeds,splitName)
%EVALUATE_FMANET_VARIANT_ENSEMBLE Probability-average frozen FMANet seeds.
if nargin < 1, datasetFile = 'paper_multirate_calibrated100ms_1000.mat'; end
if nargin < 2, variant = 'diagnostic'; end
if nargin < 3, seeds = [26000 26001 26002]; end
if nargin < 4, splitName = 'validation'; end
variant = string(variant); splitName = string(splitName);
projectFolder = artifact_root();
[~,datasetStem] = fileparts(datasetFile);
data = load(fullfile(projectFolder,datasetFile),'electrical','thermal', ...
    'physicsFeatures','featureNames','configuration','labels','split');
mask = data.split==splitName; truth = data.labels(mask);
rawFeatures = data.physicsFeatures;
if startsWith(variant,"diagnostic")
    diagnostics = compute_fault_diagnostic_features(data.electrical, ...
        data.thermal,data.physicsFeatures,data.featureNames,data.configuration);
    rawFeatures = [rawFeatures diagnostics];
end
scoreSum = [];
for seedIndex = 1:numel(seeds)
    % Frozen development models were selected and saved on validation.
    tag = "v";
    model = load(fullfile(projectFolder,sprintf( ...
        '%s_fmanet_%s_%s_seed%d_model.mat',datasetStem,variant,tag, ...
        seeds(seedIndex))),'network','electricalMean','electricalStd', ...
        'thermalMean','thermalStd','featureMean','featureStd', ...
        'operatingColumns');
    electrical = permute((data.electrical(:,:,mask)-model.electricalMean)./ ...
        model.electricalStd,[2 1 3]);
    thermal = permute((data.thermal(:,:,mask)-model.thermalMean)./ ...
        model.thermalStd,[2 1 3]);
    features = single((rawFeatures(mask,:)-model.featureMean)./model.featureStd);
    operating = features(:,model.operatingColumns);
    datastore = combine(arrayDatastore(electrical,'IterationDimension',3), ...
        arrayDatastore(thermal,'IterationDimension',3), ...
        arrayDatastore(features),arrayDatastore(operating));
    scores = minibatchpredict(model.network,datastore,'MiniBatchSize',64);
    if isempty(scoreSum), scoreSum = double(scores); ...
    else, scoreSum = scoreSum+double(scores); end
end
ensembleScores = scoreSum/numel(seeds);
prediction = scores2label(ensembleScores,categories(truth));
[results,perClass] = metrics(truth,prediction,ensembleScores);
results.variant = variant; results.split = splitName;
results = movevars(results,{'variant','split'},'Before',1);
[ciLow,ciHigh] = bootstrapAccuracyCI(truth,prediction,5000);
mcnemarP = NaN;
if splitName=="test"
    referenceFile = fullfile(projectFolder,[datasetStem '_statistical_results.mat']);
    if isfile(referenceFile)
        reference = load(referenceFile,'truth','ensemblePrediction');
        if isequal(truth,reference.truth)
            mcnemarP = exactMcNemar(truth,prediction, ...
                reference.ensemblePrediction);
        end
    end
end
outputStem = sprintf('%s_fmanet_%s_%s_ensemble',datasetStem,variant,splitName);
writetable(results,fullfile(projectFolder,[outputStem '_results.csv']));
writetable(perClass,fullfile(projectFolder,[outputStem '_per_class.csv']));
save(fullfile(projectFolder,[outputStem '_results.mat']),'results','perClass', ...
    'truth','prediction','ensembleScores','ciLow','ciHigh','mcnemarP','-v7.3');
disp(results); disp(perClass);
fprintf('FMANet ensemble 95%% CI: [%.4f, %.4f]\n',ciLow,ciHigh);
if ~isnan(mcnemarP), fprintf('McNemar p vs reference: %.8f\n',mcnemarP); end
end

function [results,perClass] = metrics(truth,prediction,scores)
order = categories(truth); matrix = confusionmat(truth,prediction,'Order',order);
recall = diag(matrix)./max(sum(matrix,2),1);
precision = diag(matrix)./max(sum(matrix,1)',1);
f1 = 2*(precision.*recall)./max(precision+recall,eps);
accuracy = sum(diag(matrix))/sum(matrix,'all');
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
results = table(accuracy,mean(recall),mean(f1),nll,brier,ece, ...
    'VariableNames',{'accuracy','balanced_accuracy','macro_f1','nll', ...
    'brier','ece'});
perClass = table(string(order),precision,recall,f1,sum(matrix,2), ...
    'VariableNames',{'class','precision','recall','f1','support'});
end

function [lower,upper] = bootstrapAccuracyCI(truth,prediction,repetitions)
stream = RandStream('mt19937ar','Seed',26000); n = numel(truth);
values = zeros(repetitions,1);
for repetition = 1:repetitions
    rows = randi(stream,n,n,1); values(repetition) = mean(truth(rows)==prediction(rows));
end
bounds = prctile(values,[2.5 97.5]); lower = bounds(1); upper = bounds(2);
end

function p = exactMcNemar(truth,predictionA,predictionB)
a = predictionA==truth; b = predictionB==truth;
nA = sum(a & ~b); nB = sum(~a & b); n = nA+nB;
if n==0, p = 1; else, p = min(1,2*binocdf(min(nA,nB),n,0.5)); end
end
