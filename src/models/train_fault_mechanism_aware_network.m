function [results,network] = train_fault_mechanism_aware_network( ...
    datasetFile,seed,evaluationSplit,showPlots,variant)
%TRAIN_FAULT_MECHANISM_AWARE_NETWORK Operating-point-conditioned fusion.
% The development protocol evaluates on validation only. Use evaluationSplit
% "test" only after the architecture and all hyperparameters are frozen.
% Variants: full, targeted_loss, diagnostic, diagnostic_targeted,
% no_conditioning, no_interactions, no_modality_masking.
if nargin < 1, datasetFile = 'paper_multirate_calibrated100ms_1000.mat'; end
if nargin < 2, seed = 26000; end
if nargin < 3, evaluationSplit = "validation"; end
if nargin < 4, showPlots = false; end
if nargin < 5, variant = "full"; end
evaluationSplit = string(validatestring(evaluationSplit, ...
    {'validation','test'}));
variant = string(validatestring(variant,{'full','no_conditioning', ...
    'no_interactions','no_modality_masking','targeted_loss','diagnostic', ...
    'diagnostic_targeted'}));
rng(seed,'twister');
projectFolder = artifact_root();
saved = load(fullfile(projectFolder,datasetFile),'electrical','thermal', ...
    'physicsFeatures','labels','split','featureNames','configuration');
trainMask = saved.split=="train";
validationMask = saved.split=="validation";
evaluationMask = saved.split==evaluationSplit;

[electrical,electricalMean,electricalStd] = normalizeSequence( ...
    saved.electrical,trainMask);
[thermal,thermalMean,thermalStd] = normalizeSequence(saved.thermal,trainMask);
operatingColumns = find(ismember(string(saved.featureNames), ...
    ["speed_command_rpm","load_command_Nm"]));
if numel(operatingColumns)~=2
    error('FMANet:OperatingPointMissing', ...
        'Expected speed_command_rpm and load_command_Nm features.');
end
rawFeatures = saved.physicsFeatures;
diagnosticNames = strings(0,1);
if startsWith(variant,"diagnostic")
    [diagnostics,diagnosticNames] = compute_fault_diagnostic_features( ...
        saved.electrical,saved.thermal,saved.physicsFeatures, ...
        saved.featureNames,saved.configuration);
    rawFeatures = [rawFeatures diagnostics];
end
[features,featureMean,featureStd] = normalizeFeatures(rawFeatures,trainMask);
operatingPoint = features(:,operatingColumns);
if variant=="no_conditioning"
    % Keep the same parameter count while removing operating-point content;
    % the three gates can learn only constant modality scaling.
    operatingPoint(:) = 0;
end
electrical = permute(electrical,[2 1 3]);
thermal = permute(thermal,[2 1 3]);

trainData = makeDatastore(electrical(:,:,trainMask), ...
    thermal(:,:,trainMask),features(trainMask,:), ...
    operatingPoint(trainMask,:),saved.labels(trainMask),true);
if variant~="no_modality_masking"
    trainData = transform(trainData,@applyModalityMasking);
end
validationData = makeDatastore(electrical(:,:,validationMask), ...
    thermal(:,:,validationMask),features(validationMask,:), ...
    operatingPoint(validationMask,:),saved.labels(validationMask),true);
evaluationData = makeDatastore(electrical(:,:,evaluationMask), ...
    thermal(:,:,evaluationMask),features(evaluationMask,:), ...
    operatingPoint(evaluationMask,:),saved.labels(evaluationMask),false);

numberOfClasses = numel(categories(saved.labels));
classOrder = categories(saved.labels);
healthyIndex = find(strcmp(classOrder,'healthy'));
rdsIndex = find(strcmp(classOrder,'rds_aging'));
if isempty(healthyIndex) || isempty(rdsIndex)
    error('FMANet:TargetClassesMissing','Healthy or Rds-aging class missing.');
end
network = buildMechanismAwareNetwork(size(electrical,2),size(thermal,2), ...
    size(features,2),numberOfClasses,variant);
iterationsPerEpoch = ceil(sum(trainMask)/32);
if showPlots, plotSetting = 'training-progress'; else, plotSetting = 'none'; end
options = trainingOptions('adam', ...
    'InitialLearnRate',5e-4, ...
    'LearnRateSchedule','piecewise', ...
    'LearnRateDropPeriod',18, ...
    'LearnRateDropFactor',0.35, ...
    'L2Regularization',7e-4, ...
    'GradientThreshold',5, ...
    'MaxEpochs',90, ...
    'MiniBatchSize',32, ...
    'Shuffle','every-epoch', ...
    'ValidationData',validationData, ...
    'ValidationFrequency',iterationsPerEpoch, ...
    'ValidationPatience',12, ...
    'Metrics','accuracy', ...
    'OutputNetwork','best-validation', ...
    'ExecutionEnvironment','auto', ...
    'Plots',plotSetting, ...
    'Verbose',true);

if variant=="targeted_loss" || variant=="diagnostic_targeted"
    lossFunction = @(Y,T) mechanismAwareLoss(Y,T,healthyIndex,rdsIndex);
else
    lossFunction = 'crossentropy';
end
[network,trainingInfo] = trainnet(trainData,network,lossFunction,options);
scores = minibatchpredict(network,evaluationData,'MiniBatchSize',64);
prediction = scores2label(scores,classOrder);
truth = saved.labels(evaluationMask);
[results,perClass] = classificationMetrics(truth,prediction,classOrder,scores);
results.seed = seed;
results.variant = string(variant);
results.evaluation_split = string(evaluationSplit);
results = movevars(results,{'variant','seed','evaluation_split'},'Before',1);
disp(results);
disp(perClass);

[~,datasetStem] = fileparts(datasetFile);
splitTag = extractBefore(string(evaluationSplit),2);
outputStem = sprintf('%s_fmanet_%s_%s_seed%d',datasetStem,variant, ...
    splitTag,seed);
writetable(results,fullfile(projectFolder,[outputStem '_results.csv']));
writetable(perClass,fullfile(projectFolder,[outputStem '_per_class.csv']));
figure('Color','w','Name','FMANet confusion matrix');
confusionchart(truth,prediction,'Title',sprintf('FMANet %s (%s)', ...
    variant,evaluationSplit),'RowSummary','row-normalized', ...
    'ColumnSummary','column-normalized');
exportgraphics(gcf,fullfile(projectFolder,[outputStem '_confusion.png']), ...
    'Resolution',180);
save(fullfile(projectFolder,[outputStem '_model.mat']),'network','trainingInfo', ...
    'results','perClass','truth','prediction','scores','electricalMean', ...
    'electricalStd','thermalMean','thermalStd','featureMean','featureStd', ...
    'operatingColumns','diagnosticNames','variant','seed','evaluationSplit', ...
    '-v7.3');
end

function data = makeDatastore(electrical,thermal,features,operating,labels, ...
    includeLabels)
parts = {arrayDatastore(electrical,'IterationDimension',3), ...
    arrayDatastore(thermal,'IterationDimension',3), ...
    arrayDatastore(features),arrayDatastore(operating)};
if includeLabels, parts{end+1} = arrayDatastore(labels); end
data = combine(parts{:});
end

function output = applyModalityMasking(input)
% Mask at most one complete normalized modality in 30% of training reads.
output = input;
if rand<0.30
    branch = randi(3);
    output{branch} = zeros(size(output{branch}),'like',output{branch});
end
end

function network = buildMechanismAwareNetwork(electricalChannels, ...
    thermalChannels,numberOfFeatures,numberOfClasses,variant)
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
    fullyConnectedLayer(48,'Name','e_latent')
    reluLayer('Name','e_latent_relu')
    dropoutLayer(0.12,'Name','e_feature_dropout')];
thermalBranch = [
    sequenceInputLayer(thermalChannels,'Name','thermal_input')
    convolution1dLayer(11,24,'Padding','same','Name','t_conv1')
    batchNormalizationLayer('Name','t_bn1')
    reluLayer('Name','t_relu1')
    convolution1dLayer(7,48,'Padding','same','DilationFactor',2, ...
        'Name','t_conv2')
    batchNormalizationLayer('Name','t_bn2')
    reluLayer('Name','t_relu2')
    convolution1dLayer(5,64,'Padding','same','DilationFactor',4, ...
        'Name','t_conv3')
    reluLayer('Name','t_relu3')
    globalAveragePooling1dLayer('Name','t_gap')
    fullyConnectedLayer(48,'Name','t_latent')
    reluLayer('Name','t_latent_relu')
    dropoutLayer(0.12,'Name','t_feature_dropout')];
physicsBranch = [
    featureInputLayer(numberOfFeatures,'Name','physics_input')
    fullyConnectedLayer(96,'Name','p_fc1')
    batchNormalizationLayer('Name','p_bn1')
    reluLayer('Name','p_relu1')
    dropoutLayer(0.15,'Name','p_dropout1')
    fullyConnectedLayer(48,'Name','p_latent')
    reluLayer('Name','p_latent_relu')
    dropoutLayer(0.12,'Name','p_feature_dropout')];
operatingBranch = [
    featureInputLayer(2,'Name','operating_input')
    fullyConnectedLayer(32,'Name','op_fc1')
    batchNormalizationLayer('Name','op_bn1')
    reluLayer('Name','op_relu')];
graph = addLayers(graph,electricalBranch);
graph = addLayers(graph,thermalBranch);
graph = addLayers(graph,physicsBranch);
graph = addLayers(graph,operatingBranch);

graph = addConditioningGate(graph,'e','e_feature_dropout');
graph = addConditioningGate(graph,'t','t_feature_dropout');
graph = addConditioningGate(graph,'p','p_feature_dropout');
eOutput = 'e_conditioned';
tOutput = 't_conditioned';
pOutput = 'p_conditioned';

if variant=="no_interactions"
    fusion = concatenationLayer(1,3,'Name','mechanism_fusion');
    graph = addLayers(graph,fusion);
    graph = connectLayers(graph,eOutput,'mechanism_fusion/in1');
    graph = connectLayers(graph,tOutput,'mechanism_fusion/in2');
    graph = connectLayers(graph,pOutput,'mechanism_fusion/in3');
    fusionWidth = 112;
else
    agingInteraction = multiplicationLayer(2,'Name','aging_interaction');
    coolingInteraction = multiplicationLayer(2,'Name','cooling_interaction');
    fusion = concatenationLayer(1,5,'Name','mechanism_fusion');
    graph = addLayers(graph,agingInteraction);
    graph = addLayers(graph,coolingInteraction);
    graph = addLayers(graph,fusion);
    graph = connectLayers(graph,eOutput,'aging_interaction/in1');
    graph = connectLayers(graph,pOutput,'aging_interaction/in2');
    graph = connectLayers(graph,tOutput,'cooling_interaction/in1');
    graph = connectLayers(graph,pOutput,'cooling_interaction/in2');
    graph = connectLayers(graph,eOutput,'mechanism_fusion/in1');
    graph = connectLayers(graph,tOutput,'mechanism_fusion/in2');
    graph = connectLayers(graph,pOutput,'mechanism_fusion/in3');
    graph = connectLayers(graph,'aging_interaction','mechanism_fusion/in4');
    graph = connectLayers(graph,'cooling_interaction','mechanism_fusion/in5');
    fusionWidth = 144;
end
head = [
    fullyConnectedLayer(fusionWidth,'Name','fusion_fc1')
    batchNormalizationLayer('Name','fusion_bn1')
    reluLayer('Name','fusion_relu1')
    dropoutLayer(0.35,'Name','fusion_dropout1')
    fullyConnectedLayer(64,'Name','fusion_fc2')
    reluLayer('Name','fusion_relu2')
    dropoutLayer(0.20,'Name','fusion_dropout2')
    fullyConnectedLayer(numberOfClasses,'Name','class_scores')
    softmaxLayer('Name','class_probabilities')];
graph = addLayers(graph,head);
graph = connectLayers(graph,'mechanism_fusion','fusion_fc1');
network = dlnetwork(graph);
end

function graph = addConditioningGate(graph,prefix,latentName)
gate = [
    fullyConnectedLayer(48,'Name',[prefix '_gate_fc'])
    sigmoidLayer('Name',[prefix '_gate'])];
conditioned = multiplicationLayer(2,'Name',[prefix '_conditioned']);
graph = addLayers(graph,gate);
graph = addLayers(graph,conditioned);
graph = connectLayers(graph,'op_relu',[prefix '_gate_fc']);
graph = connectLayers(graph,latentName,[prefix '_conditioned/in1']);
graph = connectLayers(graph,[prefix '_gate'],[prefix '_conditioned/in2']);
end

function loss = mechanismAwareLoss(Y,T,healthyIndex,rdsIndex)
% Four-class CE plus hierarchical healthy/fault and healthy/Rds objectives.
baseLoss = crossentropy(Y,T);
smallValue = 1e-7;
healthyProbability = max(Y(healthyIndex,:),smallValue);
rdsProbability = max(Y(rdsIndex,:),smallValue);
pairProbability = max(healthyProbability+rdsProbability,smallValue);
healthyConditional = healthyProbability./pairProbability;
rdsConditional = rdsProbability./pairProbability;
pairRows = T(healthyIndex,:)+T(rdsIndex,:);
pairLogLikelihood = T(healthyIndex,:).*log(healthyConditional) + ...
    T(rdsIndex,:).*log(rdsConditional);
pairLoss = -sum(pairRows.*pairLogLikelihood,'all')/ ...
    max(sum(pairRows,'all'),1);
healthyTarget = T(healthyIndex,:);
faultProbability = max(1-healthyProbability,smallValue);
faultLoss = -mean(healthyTarget.*log(healthyProbability) + ...
    (1-healthyTarget).*log(faultProbability),'all');
loss = baseLoss+0.25*pairLoss+0.10*faultLoss;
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

function [results,perClass] = classificationMetrics(truth,prediction,order,scores)
matrix = confusionmat(truth,prediction,'Order',order);
recall = diag(matrix)./max(sum(matrix,2),1);
precision = diag(matrix)./max(sum(matrix,1)',1);
f1 = 2*(precision.*recall)./max(precision+recall,eps);
accuracy = sum(diag(matrix))/sum(matrix,'all');
numberOfClasses = numel(order);
targets = zeros(numel(truth),numberOfClasses);
for classIndex = 1:numberOfClasses
    targets(:,classIndex) = truth==order{classIndex};
end
probabilities = max(min(double(scores),1-eps),eps);
nll = -mean(sum(targets.*log(probabilities),2));
brier = mean(sum((probabilities-targets).^2,2));
ece = expectedCalibrationError(truth,prediction,probabilities,10);
results = table(accuracy,mean(recall),mean(f1),nll,brier,ece, ...
    'VariableNames',{'accuracy','balanced_accuracy','macro_f1','nll', ...
    'brier','ece'});
perClass = table(string(order),precision,recall,f1,sum(matrix,2), ...
    'VariableNames',{'class','precision','recall','f1','support'});
end

function ece = expectedCalibrationError(truth,prediction,scores,numberOfBins)
confidence = max(scores,[],2);
correct = prediction==truth;
edges = linspace(0,1,numberOfBins+1);
ece = 0;
for bin = 1:numberOfBins
    if bin<numberOfBins
        rows = confidence>=edges(bin) & confidence<edges(bin+1);
    else
        rows = confidence>=edges(bin) & confidence<=edges(bin+1);
    end
    if any(rows)
        ece = ece+mean(rows)*abs(mean(correct(rows))-mean(confidence(rows)));
    end
end
end
