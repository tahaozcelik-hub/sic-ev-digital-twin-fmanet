function results = train_fusion_split_classical_baselines(datasetFile,outputStem)
%TRAIN_FUSION_SPLIT_CLASSICAL_BASELINES Classical models on identical split.
if nargin < 1, datasetFile = 'paper_multirate_fusion_399.mat'; end
projectFolder = artifact_root();
if nargin < 2
    [~,datasetStem] = fileparts(datasetFile);
    outputStem = [datasetStem '_classical'];
end
s = load(fullfile(projectFolder,datasetFile),'physicsFeatures','labels','split');
trainMask = s.split=="train";
testMask = s.split=="test";
XTrain = s.physicsFeatures(trainMask,:);
YTrain = s.labels(trainMask);
XTest = s.physicsFeatures(testMask,:);
YTest = s.labels(testMask);
rng(14900,'twister');

models = {
    fitctree(XTrain,YTrain,'MaxNumSplits',18,'MinLeafSize',3)
    fitcecoc(XTrain,YTrain,'Learners', ...
        templateSVM('KernelFunction','rbf','Standardize',true))
    fitcensemble(XTrain,YTrain,'Method','Bag','NumLearningCycles',200)
    fitcknn(XTrain,YTrain,'NumNeighbors',5,'Standardize',true)
    fitcdiscr(XTrain,YTrain,'DiscrimType','pseudoLinear')};
modelNames = ["Decision tree";"RBF SVM";"Bagged trees";"k-NN";"LDA"];
accuracy = zeros(numel(models),1);
balancedAccuracy = zeros(numel(models),1);
macroF1 = zeros(numel(models),1);
predictions = cell(numel(models),1);
classOrder = categories(s.labels);
for modelIndex = 1:numel(models)
    predictions{modelIndex} = predict(models{modelIndex},XTest);
    [accuracy(modelIndex),balancedAccuracy(modelIndex),macroF1(modelIndex)] = ...
        metrics(YTest,predictions{modelIndex},classOrder);
end
results = table(modelNames,accuracy,balancedAccuracy,macroF1, ...
    'VariableNames',{'model','accuracy','balanced_accuracy','macro_f1'});
writetable(results,fullfile(projectFolder,[outputStem '_results.csv']));
disp(results);
[~,best] = max(balancedAccuracy);
figure('Color','w','Name','Fair classical baseline confusion matrix');
confusionchart(YTest,predictions{best},'Title',char(modelNames(best)), ...
    'RowSummary','row-normalized','ColumnSummary','column-normalized');
exportgraphics(gcf,fullfile(projectFolder,[outputStem '_confusion.png']), ...
    'Resolution',180);
save(fullfile(projectFolder,[outputStem '_models.mat']), ...
    'models','predictions','YTest','results','-v7.3');
end

function [accuracy,balancedAccuracy,macroF1] = metrics(truth,prediction,order)
matrix = confusionmat(truth,prediction,'Order',order);
recall = diag(matrix)./max(sum(matrix,2),1);
precision = diag(matrix)./max(sum(matrix,1)',1);
f1 = 2*(precision.*recall)./max(precision+recall,eps);
accuracy = sum(diag(matrix))/sum(matrix,'all');
balancedAccuracy = mean(recall);
macroF1 = mean(f1);
end
