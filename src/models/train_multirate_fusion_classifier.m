function [results,network] = train_multirate_fusion_classifier( ...
    datasetFile,mode,seed,showPlots)
%TRAIN_MULTIRATE_FUSION_CLASSIFIER Multi-input physics-guided classifier.
% Modes: fusion, electrical, thermal, physics.
% Example:
%   train_multirate_fusion_classifier('paper_multirate_fusion_399.mat', ...
%       'fusion',14900,true)

if nargin < 1, datasetFile = 'paper_multirate_fusion_399.mat'; end
if nargin < 2, mode = 'fusion'; end
if nargin < 3, seed = 14900; end
if nargin < 4, showPlots = true; end
mode = validatestring(mode,{'fusion','electrical','thermal','physics'});
rng(seed,'twister');
projectFolder = artifact_root();
saved = load(fullfile(projectFolder,datasetFile));
trainMask = saved.split=="train";
validationMask = saved.split=="validation";
testMask = saved.split=="test";

[electrical,electricalMean,electricalStd] = normalizeSequence( ...
    saved.electrical,trainMask);
[thermal,thermalMean,thermalStd] = normalizeSequence(saved.thermal,trainMask);
[features,featureMean,featureStd] = normalizeFeatures( ...
    saved.physicsFeatures,trainMask);
% Generic trainnet datastores expect time-by-channel sequence matrices.
electrical = permute(electrical,[2 1 3]);
thermal = permute(thermal,[2 1 3]);

trainData = makeDatastore(mode,electrical(:,:,trainMask), ...
    thermal(:,:,trainMask),features(trainMask,:),saved.labels(trainMask),true);
validationData = makeDatastore(mode,electrical(:,:,validationMask), ...
    thermal(:,:,validationMask),features(validationMask,:), ...
    saved.labels(validationMask),true);
testData = makeDatastore(mode,electrical(:,:,testMask), ...
    thermal(:,:,testMask),features(testMask,:),saved.labels(testMask),false);

numberOfClasses = numel(categories(saved.labels));
network = buildNetwork(mode,size(electrical,2),size(thermal,2), ...
    size(features,2),numberOfClasses);
iterationsPerEpoch = ceil(sum(trainMask)/32);
if showPlots, plotSetting = 'training-progress'; else, plotSetting = 'none'; end
options = trainingOptions('adam', ...
    'InitialLearnRate',7e-4, ...
    'LearnRateSchedule','piecewise', ...
    'LearnRateDropPeriod',20, ...
    'LearnRateDropFactor',0.35, ...
    'L2Regularization',5e-4, ...
    'GradientThreshold',5, ...
    'MaxEpochs',100, ...
    'MiniBatchSize',32, ...
    'Shuffle','every-epoch', ...
    'ValidationData',validationData, ...
    'ValidationFrequency',iterationsPerEpoch, ...
    'ValidationPatience',15, ...
    'Metrics','accuracy', ...
    'OutputNetwork','best-validation', ...
    'ExecutionEnvironment','auto', ...
    'Plots',plotSetting, ...
    'Verbose',true);

[network,trainingInfo] = trainnet(trainData,network,'crossentropy',options);
scores = minibatchpredict(network,testData,'MiniBatchSize',64);
classOrder = categories(saved.labels);
prediction = scores2label(scores,classOrder);
truth = saved.labels(testMask);
[results,perClass] = classificationMetrics(truth,prediction,classOrder);
results.mode = string(mode);
results.seed = seed;
results = movevars(results,{'mode','seed'},'Before',1);
disp(results);
disp(perClass);

[~,datasetStem] = fileparts(datasetFile);
outputStem = sprintf('%s_%s_seed%d',datasetStem,mode,seed);
writetable(results,fullfile(projectFolder,[outputStem '_results.csv']));
writetable(perClass,fullfile(projectFolder,[outputStem '_per_class.csv']));
figure('Color','w','Name',[mode ' confusion matrix']);
confusionchart(truth,prediction,'Title',['Multi-rate ' mode], ...
    'RowSummary','row-normalized','ColumnSummary','column-normalized');
exportgraphics(gcf,fullfile(projectFolder,[outputStem '_confusion.png']), ...
    'Resolution',180);
save(fullfile(projectFolder,[outputStem '_model.mat']),'network','trainingInfo', ...
    'results','perClass','truth','prediction','scores','electricalMean', ...
    'electricalStd','thermalMean','thermalStd','featureMean','featureStd', ...
    'mode','seed','-v7.3');
end

function datastore = makeDatastore(mode,electrical,thermal,features,labels,includeLabels)
switch mode
    case 'fusion'
        parts = {arrayDatastore(electrical,'IterationDimension',3), ...
            arrayDatastore(thermal,'IterationDimension',3), ...
            arrayDatastore(features)};
    case 'electrical'
        parts = {arrayDatastore(electrical,'IterationDimension',3)};
    case 'thermal'
        parts = {arrayDatastore(thermal,'IterationDimension',3)};
    case 'physics'
        parts = {arrayDatastore(features)};
end
if includeLabels, parts{end+1} = arrayDatastore(labels); end
if isscalar(parts)
    datastore = parts{1};
else
    datastore = combine(parts{:});
end
end

function network = buildNetwork(mode,electricalChannels,thermalChannels, ...
    numberOfFeatures,numberOfClasses)
switch mode
    case 'fusion'
        graph = layerGraph;
        electricalBranch = [
            sequenceInputLayer(electricalChannels,'Name','electrical_input')
            convolution1dLayer(9,32,'Padding','same','Name','e_conv1')
            batchNormalizationLayer('Name','e_bn1')
            reluLayer('Name','e_relu1')
            convolution1dLayer(7,64,'Stride',2,'Padding','same','Name','e_conv2')
            batchNormalizationLayer('Name','e_bn2')
            reluLayer('Name','e_relu2')
            convolution1dLayer(5,96,'Stride',2,'Padding','same','Name','e_conv3')
            batchNormalizationLayer('Name','e_bn3')
            reluLayer('Name','e_relu3')
            globalAveragePooling1dLayer('Name','e_gap')
            fullyConnectedLayer(64,'Name','e_embedding')
            reluLayer('Name','e_embedding_relu')];
        thermalBranch = [
            sequenceInputLayer(thermalChannels,'Name','thermal_input')
            convolution1dLayer(11,16,'Padding','same','Name','t_conv1')
            batchNormalizationLayer('Name','t_bn1')
            reluLayer('Name','t_relu1')
            convolution1dLayer(7,32,'Padding','same','DilationFactor',2, ...
                'Name','t_conv2')
            batchNormalizationLayer('Name','t_bn2')
            reluLayer('Name','t_relu2')
            convolution1dLayer(5,48,'Padding','same','DilationFactor',4, ...
                'Name','t_conv3')
            reluLayer('Name','t_relu3')
            globalAveragePooling1dLayer('Name','t_gap')
            fullyConnectedLayer(32,'Name','t_embedding')
            reluLayer('Name','t_embedding_relu')];
        featureBranch = [
            featureInputLayer(numberOfFeatures,'Name','physics_input')
            fullyConnectedLayer(64,'Name','p_fc1')
            batchNormalizationLayer('Name','p_bn1')
            reluLayer('Name','p_relu1')
            dropoutLayer(0.20,'Name','p_dropout')
            fullyConnectedLayer(32,'Name','p_embedding')
            reluLayer('Name','p_embedding_relu')];
        fusionHead = [
            concatenationLayer(1,3,'Name','fusion')
            fullyConnectedLayer(96,'Name','fusion_fc')
            batchNormalizationLayer('Name','fusion_bn')
            reluLayer('Name','fusion_relu')
            dropoutLayer(0.35,'Name','fusion_dropout')
            fullyConnectedLayer(numberOfClasses,'Name','class_scores')
            softmaxLayer('Name','class_probabilities')];
        graph = addLayers(graph,electricalBranch);
        graph = addLayers(graph,thermalBranch);
        graph = addLayers(graph,featureBranch);
        graph = addLayers(graph,fusionHead);
        graph = connectLayers(graph,'e_embedding_relu','fusion/in1');
        graph = connectLayers(graph,'t_embedding_relu','fusion/in2');
        graph = connectLayers(graph,'p_embedding_relu','fusion/in3');
        network = dlnetwork(graph);
    case 'electrical'
        network = dlnetwork([
            sequenceInputLayer(electricalChannels,'Name','electrical_input')
            convolution1dLayer(9,32,'Padding','same')
            batchNormalizationLayer
            reluLayer
            convolution1dLayer(7,64,'Stride',2,'Padding','same')
            batchNormalizationLayer
            reluLayer
            convolution1dLayer(5,96,'Stride',2,'Padding','same')
            reluLayer
            globalAveragePooling1dLayer
            dropoutLayer(0.30)
            fullyConnectedLayer(numberOfClasses)
            softmaxLayer]);
    case 'thermal'
        network = dlnetwork([
            sequenceInputLayer(thermalChannels,'Name','thermal_input')
            convolution1dLayer(11,16,'Padding','same')
            batchNormalizationLayer
            reluLayer
            convolution1dLayer(7,32,'Padding','same','DilationFactor',2)
            reluLayer
            globalAveragePooling1dLayer
            dropoutLayer(0.25)
            fullyConnectedLayer(numberOfClasses)
            softmaxLayer]);
    case 'physics'
        network = dlnetwork([
            featureInputLayer(numberOfFeatures,'Name','physics_input')
            fullyConnectedLayer(64)
            batchNormalizationLayer
            reluLayer
            dropoutLayer(0.30)
            fullyConnectedLayer(32)
            reluLayer
            fullyConnectedLayer(numberOfClasses)
            softmaxLayer]);
end
end

function [normalized,mu,sigma] = normalizeSequence(sequence,trainMask)
mu = mean(sequence(:,:,trainMask),[2 3]);
sigma = std(sequence(:,:,trainMask),0,[2 3]);
sigma(sigma<1e-6) = 1;
normalized = (sequence-mu)./sigma;
end

function [normalized,mu,sigma] = normalizeFeatures(features,trainMask)
mu = mean(features(trainMask,:),1);
sigma = std(features(trainMask,:),0,1);
sigma(sigma<1e-6) = 1;
normalized = single((features-mu)./sigma);
end

function [results,perClass] = classificationMetrics(truth,prediction,classOrder)
matrix = confusionmat(truth,prediction,'Order',classOrder);
recall = diag(matrix)./max(sum(matrix,2),1);
precision = diag(matrix)./max(sum(matrix,1)',1);
f1 = 2*(precision.*recall)./max(precision+recall,eps);
accuracy = sum(diag(matrix))/sum(matrix,'all');
results = table(accuracy,mean(recall),mean(f1), ...
    'VariableNames',{'accuracy','balanced_accuracy','macro_f1'});
perClass = table(string(classOrder),precision,recall,f1,sum(matrix,2), ...
    'VariableNames',{'class','precision','recall','f1','support'});
end
