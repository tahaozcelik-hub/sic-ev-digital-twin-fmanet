function efficiency = measure_fusion_efficiency(datasetFile,seed)
%MEASURE_FUSION_EFFICIENCY Report parameter count and batch latency.
if nargin < 1, datasetFile = 'paper_multirate_calibrated_399.mat'; end
if nargin < 2, seed = 14900; end
projectFolder = artifact_root();
[~,datasetStem] = fileparts(datasetFile);
modelFile = fullfile(projectFolder,sprintf('%s_fusion_seed%d_model.mat', ...
    datasetStem,seed));
model = load(modelFile,'network','electricalMean','electricalStd', ...
    'thermalMean','thermalStd','featureMean','featureStd');
data = load(fullfile(projectFolder,datasetFile),'electrical','thermal', ...
    'physicsFeatures','split');
mask = data.split=="test";
e = permute((data.electrical(:,:,mask)-model.electricalMean)./ ...
    model.electricalStd,[2 1 3]);
t = permute((data.thermal(:,:,mask)-model.thermalMean)./ ...
    model.thermalStd,[2 1 3]);
p = single((data.physicsFeatures(mask,:)-model.featureMean)./model.featureStd);
numberOfSamples = sum(mask);
numberOfParameters = sum(cellfun(@numel,model.network.Learnables.Value));
modelBytes = dir(modelFile).bytes;
cpuMilliseconds = benchmark(model.network,e,t,p,'cpu',numberOfSamples);
try
    gpuMilliseconds = benchmark(model.network,e,t,p,'gpu',numberOfSamples);
catch errorInfo
    warning('FusionEfficiency:GPUUnavailable','GPU benchmark unavailable: %s', ...
        errorInfo.message);
    gpuMilliseconds = NaN;
end
efficiency = table(numberOfParameters,modelBytes/1024^2,numberOfSamples, ...
    cpuMilliseconds,gpuMilliseconds, ...
    'VariableNames',{'parameters','model_file_MB','test_scenarios', ...
    'cpu_ms_per_scenario','gpu_ms_per_scenario'});
writetable(efficiency,fullfile(projectFolder,[datasetStem '_efficiency.csv']));
disp(efficiency);
end

function milliseconds = benchmark(network,e,t,p,environment,numberOfSamples)
repetitions = 10;
elapsed = zeros(repetitions,1);
for repetition = 1:repetitions+2
    datastore = combine( ...
        arrayDatastore(e,'IterationDimension',3), ...
        arrayDatastore(t,'IterationDimension',3),arrayDatastore(p));
    started = tic;
    minibatchpredict(network,datastore,'MiniBatchSize',64, ...
        'ExecutionEnvironment',environment);
    if repetition>2, elapsed(repetition-2) = toc(started); end
end
milliseconds = 1000*median(elapsed)/numberOfSamples;
end
