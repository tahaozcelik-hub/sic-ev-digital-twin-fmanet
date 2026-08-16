function comparison = summarize_ieee_experiments(datasetFile)
%SUMMARIZE_IEEE_EXPERIMENTS Aggregate fair baselines, ablations, and ensemble.
if nargin < 1
    datasetFile = 'paper_multirate_calibrated_399.mat';
end
projectFolder = artifact_root();
[~,datasetStem] = fileparts(datasetFile);
ablation = readtable(fullfile(projectFolder, ...
    [datasetStem '_ablation_summary.csv']), ...
    'TextType','string');
classicalStem = [datasetStem '_classical'];
classicalResultsFile = fullfile(projectFolder,[classicalStem '_results.csv']);
classicalModelsFile = fullfile(projectFolder,[classicalStem '_models.mat']);
if ~isfile(classicalResultsFile) && ...
        strcmp(datasetStem,'paper_multirate_calibrated_399')
    classicalResultsFile = fullfile(projectFolder,'paper_fair_classical_results.csv');
    classicalModelsFile = fullfile(projectFolder,'paper_fair_classical_models.mat');
end
classic = readtable(classicalResultsFile,'TextType','string');
seeds = [14900 14901 14902];

scoreSum = [];
for k = 1:numel(seeds)
    file = fullfile(projectFolder,sprintf( ...
        '%s_fusion_seed%d_model.mat',datasetStem,seeds(k)));
    saved = load(file,'scores','truth');
    if isempty(scoreSum)
        scoreSum = double(saved.scores);
        truth = saved.truth;
    else
        scoreSum = scoreSum+double(saved.scores);
    end
end
meanScores = scoreSum/numel(seeds);
ensemblePrediction = scores2label(meanScores,categories(truth));
[ensembleAccuracy,ensembleBalanced,ensembleF1] = metrics( ...
    truth,ensemblePrediction,categories(truth));
[ciLow,ciHigh] = bootstrapAccuracyCI(truth,ensemblePrediction,5000);

[bestClassicalAccuracy,bestClassicalIndex] = max(classic.accuracy);
classicSaved = load(classicalModelsFile, ...
    'predictions','YTest');
bestClassicalPrediction = classicSaved.predictions{bestClassicalIndex};
mcnemarP = exactMcNemar(truth,ensemblePrediction,bestClassicalPrediction);

fusionRow = ablation(ablation.mode=="fusion",:);
method = ["Random chance";"Best classical (same split)"; ...
    "Multi-rate fusion (3-seed mean)";"Multi-rate fusion ensemble"];
accuracy = [0.25;bestClassicalAccuracy;fusionRow.mean_accuracy;ensembleAccuracy];
balancedAccuracy = [0.25;classic.balanced_accuracy(bestClassicalIndex); ...
    fusionRow.mean_balanced_accuracy;ensembleBalanced];
macroF1 = [NaN;classic.macro_f1(bestClassicalIndex); ...
    fusionRow.mean_macro_f1;ensembleF1];
stdAccuracy = [NaN;NaN;fusionRow.std_accuracy;NaN];
comparison = table(method,accuracy,balancedAccuracy,macroF1,stdAccuracy, ...
    'VariableNames',{'method','accuracy','balanced_accuracy','macro_f1', ...
    'std_accuracy'});
writetable(comparison,fullfile(projectFolder, ...
    [datasetStem '_model_comparison.csv']));
disp(comparison);
fprintf('Fusion ensemble accuracy 95%% bootstrap CI: [%.3f, %.3f]\n',ciLow,ciHigh);
fprintf('Exact McNemar p-value vs best classical: %.5f\n',mcnemarP);

figure('Color','w','Name','Multi-rate ablation summary');
bar(categorical(ablation.mode),100*ablation.mean_accuracy,'FaceColor',[.16 .50 .73]);
hold on;
errorbar(categorical(ablation.mode),100*ablation.mean_accuracy, ...
    100*ablation.std_accuracy,'.k','LineWidth',1.4);
ylabel('Test accuracy (%)'); ylim([0 100]); grid on;
title('Three-seed branch ablation');
exportgraphics(gcf,fullfile(projectFolder, ...
    [datasetStem '_ablation_bar.png']), ...
    'Resolution',200);

figure('Color','w','Name','Fusion ensemble confusion matrix');
confusionchart(truth,ensemblePrediction,'Title','Three-seed fusion ensemble', ...
    'RowSummary','row-normalized','ColumnSummary','column-normalized');
exportgraphics(gcf,fullfile(projectFolder, ...
    [datasetStem '_ensemble_confusion.png']), ...
    'Resolution',200);
save(fullfile(projectFolder,[datasetStem '_statistical_results.mat']), ...
    'comparison','truth','ensemblePrediction','meanScores','ciLow','ciHigh', ...
    'mcnemarP','-v7.3');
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

function [lower,upper] = bootstrapAccuracyCI(truth,prediction,repetitions)
stream = RandStream('mt19937ar','Seed',14900);
numberOfObservations = numel(truth);
values = zeros(repetitions,1);
for repetition = 1:repetitions
    indices = randi(stream,numberOfObservations,numberOfObservations,1);
    values(repetition) = mean(truth(indices)==prediction(indices));
end
bounds = prctile(values,[2.5 97.5]);
lower = bounds(1); upper = bounds(2);
end

function p = exactMcNemar(truth,predictionA,predictionB)
aCorrect = predictionA==truth;
bCorrect = predictionB==truth;
discordantA = sum(aCorrect & ~bCorrect);
discordantB = sum(~aCorrect & bCorrect);
numberOfDiscordant = discordantA+discordantB;
if numberOfDiscordant==0
    p = 1;
else
    p = min(1,2*binocdf(min(discordantA,discordantB),numberOfDiscordant,0.5));
end
end
