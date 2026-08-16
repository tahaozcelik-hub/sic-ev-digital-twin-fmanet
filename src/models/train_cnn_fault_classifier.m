function results = train_cnn_fault_classifier(datasetFile,allowPilot)
%TRAIN_CNN_FAULT_CLASSIFIER Leakage-safe single-input multichannel 1-D CNN.
% Example: train_cnn_fault_classifier('paper_cnn_400.mat',false)
if nargin < 1, datasetFile = 'paper_cnn_400.mat'; end
if nargin < 2, allowPilot = false; end
clc; close all;
rng(14900,'twister');
projectFolder = artifact_root();
datasetFile = fullfile(projectFolder,datasetFile);
if ~isfile(datasetFile), error('Dataset not found: %s',datasetFile); end
saved = load(datasetFile, ...
    'X','windowInfo','scenarioInfo','channelNames','configuration');
if ~allowPilot && (height(saved.scenarioInfo)<80 || size(saved.X,2)<100)
    error(['Refusing to train on pilot data: %d scenarios, %d samples/window. ' ...
        'Generate paper_cnn_400.mat first, or pass allowPilot=true intentionally.'], ...
        height(saved.scenarioInfo),size(saved.X,2));
end
X = saved.X;
info = saved.windowInfo;
Y = categorical(info.fault_class);
trainMask = info.split=="train";
validationMask = info.split=="validation";
testMask = info.split=="test";

% Normalization statistics use training scenarios only.
channelMean = mean(X(:,:,trainMask),[2 3]);
channelStd = std(X(:,:,trainMask),0,[2 3]);
channelStd(channelStd<1e-6) = 1;
X = (X-channelMean)./channelStd;
XTrain = arrayToSequences(X(:,:,trainMask));
XValidation = arrayToSequences(X(:,:,validationMask));
XTest = arrayToSequences(X(:,:,testMask));
YTrain = Y(trainMask);
YValidation = Y(validationMask);
YTest = Y(testMask);

numberOfChannels = size(X,1);
numberOfClasses = numel(categories(Y));
windowSamples = size(X,2);
layers = [
    sequenceInputLayer(numberOfChannels,'MinLength',windowSamples, ...
        'Normalization','none','Name','sequence')
    convolution1dLayer(9,32,'Padding','same','Name','conv1')
    batchNormalizationLayer('Name','bn1')
    reluLayer('Name','relu1')
    maxPooling1dLayer(2,'Stride',2,'Name','pool1')
    convolution1dLayer(7,64,'Padding','same','Name','conv2')
    batchNormalizationLayer('Name','bn2')
    reluLayer('Name','relu2')
    maxPooling1dLayer(2,'Stride',2,'Name','pool2')
    convolution1dLayer(5,128,'Padding','same','Name','conv3')
    batchNormalizationLayer('Name','bn3')
    reluLayer('Name','relu3')
    convolution1dLayer(3,128,'Padding','same','Name','conv4')
    reluLayer('Name','relu4')
    globalAveragePooling1dLayer('Name','global_average')
    dropoutLayer(0.30,'Name','dropout')
    fullyConnectedLayer(numberOfClasses,'Name','classifier')
    softmaxLayer('Name','softmax')
    classificationLayer('Name','output')];

validationFrequency = max(1,floor(numel(YTrain)/64));
options = trainingOptions('adam', ...
    'InitialLearnRate',1e-3, ...
    'LearnRateSchedule','piecewise', ...
    'LearnRateDropPeriod',12, ...
    'LearnRateDropFactor',0.35, ...
    'L2Regularization',1e-4, ...
    'MaxEpochs',40, ...
    'MiniBatchSize',64, ...
    'Shuffle','every-epoch', ...
    'ValidationData',{XValidation,YValidation}, ...
    'ValidationFrequency',validationFrequency, ...
    'ValidationPatience',8, ...
    'OutputNetwork','best-validation-loss', ...
    'ExecutionEnvironment','auto', ...
    'Plots','training-progress', ...
    'Verbose',true);

network = trainNetwork(XTrain,YTrain,layers,options);
windowPrediction = classify(network,XTest,'MiniBatchSize',128);
windowAccuracy = mean(windowPrediction==YTest);
windowBalancedAccuracy = balancedAccuracy(YTest,windowPrediction);

% Majority voting produces one independent prediction per test scenario.
testInfo = info(testMask,:);
testScenarioIds = unique(testInfo.scenario_id,'stable');
scenarioTruth = categorical(strings(numel(testScenarioIds),1),categories(Y));
scenarioPrediction = scenarioTruth;
for k = 1:numel(testScenarioIds)
    rows = testInfo.scenario_id==testScenarioIds(k);
    scenarioTruth(k) = YTest(find(rows,1));
    scenarioPrediction(k) = mode(windowPrediction(rows));
end
scenarioAccuracy = mean(scenarioPrediction==scenarioTruth);
scenarioBalancedAccuracy = balancedAccuracy(scenarioTruth,scenarioPrediction);
results = table(windowAccuracy,windowBalancedAccuracy,scenarioAccuracy, ...
    scenarioBalancedAccuracy,numel(YTrain),numel(YValidation),numel(YTest), ...
    'VariableNames',{'window_accuracy','window_balanced_accuracy', ...
    'scenario_accuracy','scenario_balanced_accuracy','training_windows', ...
    'validation_windows','test_windows'});
disp(results);
[~,datasetStem] = fileparts(datasetFile);
writetable(results,fullfile(projectFolder,[datasetStem '_cnn_results.csv']));

figure('Color','w','Name','Scenario-level 1-D CNN confusion matrix');
confusionchart(scenarioTruth,scenarioPrediction, ...
    'Title','Scenario-level 1-D CNN', ...
    'RowSummary','row-normalized','ColumnSummary','column-normalized');
exportgraphics(gcf,fullfile(projectFolder,[datasetStem '_cnn_confusion.png']), ...
    'Resolution',180);
save(fullfile(projectFolder,[datasetStem '_cnn_model.mat']), ...
    'network','channelMean','channelStd','scenarioTruth','scenarioPrediction', ...
    'results','-v7.3');
end

function sequences = arrayToSequences(array)
numberOfSequences = size(array,3);
sequences = cell(numberOfSequences,1);
for k = 1:numberOfSequences
    sequences{k} = array(:,:,k);
end
end

function value = balancedAccuracy(truth,prediction)
order = categories(truth);
matrix = confusionmat(truth,prediction,'Order',order);
value = mean(diag(matrix)./max(sum(matrix,2),1));
end
