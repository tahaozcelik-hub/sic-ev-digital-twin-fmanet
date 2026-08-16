function results = train_electrothermal_classifiers(datasetFile,outputStem)
%TRAIN_ELECTROTHERMAL_CLASSIFIERS Classical ML baseline with 5-fold CV.
if nargin < 1, datasetFile = 'paper_classical_400.csv'; end
if nargin < 2, outputStem = 'paper_classical_400'; end
clc; close all;
projectFolder = artifact_root();
data = readtable(fullfile(projectFolder,datasetFile), ...
    'TextType','string');
y = categorical(data.fault_class);
excluded = {'scenario_id','fault_class','faulted_gate','fault_time_s', ...
    'rds_scale','cooling_h','coolant_C'};
predictorNames = setdiff(data.Properties.VariableNames, excluded, 'stable');
X = data{:,predictorNames};

if min(countcats(y)) < 5
    error('At least five simulations per class are required for 5-fold validation.');
end
partition = cvpartition(y,'KFold',5);
names = ["Decision tree";"RBF SVM";"Bagged trees";"k-NN";"LDA"];
predictions = cell(numel(names),1);
accuracy = zeros(numel(names),1);
balanced_accuracy = zeros(numel(names),1);

for fold = 1:partition.NumTestSets
    trainRows = training(partition,fold);
    testRows = test(partition,fold);
    models = {
        fitctree(X(trainRows,:),y(trainRows),'MaxNumSplits',18,'MinLeafSize',3)
        fitcecoc(X(trainRows,:),y(trainRows),'Learners', ...
            templateSVM('KernelFunction','rbf','Standardize',true))
        fitcensemble(X(trainRows,:),y(trainRows),'Method','Bag','NumLearningCycles',120)
        fitcknn(X(trainRows,:),y(trainRows),'NumNeighbors',5,'Standardize',true)
        fitcdiscr(X(trainRows,:),y(trainRows),'DiscrimType','pseudoLinear')};
    for modelIndex = 1:numel(models)
        if isempty(predictions{modelIndex})
            predictions{modelIndex} = categorical(strings(height(data),1),categories(y));
        end
        predictions{modelIndex}(testRows) = predict(models{modelIndex},X(testRows,:));
    end
end

for modelIndex = 1:numel(names)
    cm = confusionmat(y,predictions{modelIndex},'Order',categories(y));
    accuracy(modelIndex) = sum(diag(cm))/sum(cm,'all');
    balanced_accuracy(modelIndex) = mean(diag(cm)./max(sum(cm,2),1));
end
results = table(names,accuracy,balanced_accuracy, ...
    'VariableNames',{'model','accuracy','balanced_accuracy'});
writetable(results,fullfile(projectFolder,[outputStem '_results.csv']));
disp(results);

[~,bestIndex] = max(balanced_accuracy);
figure('Color','w','Name','Electro-thermal fault classification');
confusionchart(y,predictions{bestIndex},'Title',char(names(bestIndex)), ...
    'RowSummary','row-normalized','ColumnSummary','column-normalized');
exportgraphics(gcf,fullfile(projectFolder,[outputStem '_confusion.png']), ...
    'Resolution',180);
end
