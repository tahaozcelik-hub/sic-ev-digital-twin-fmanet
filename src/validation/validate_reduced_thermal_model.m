function summary = validate_reduced_thermal_model(cnnFile,classicalFile)
%VALIDATE_REDUCED_THERMAL_MODEL Compare reduced model with 9 ms Simscape Tj.
if nargin < 1, cnnFile = 'paper_cnn_400.mat'; end
if nargin < 2, classicalFile = 'paper_classical_400.csv'; end
projectFolder = artifact_root();
cnn = load(fullfile(projectFolder,cnnFile),'X','windowInfo','scenarioInfo', ...
    'configuration');
classic = readtable(fullfile(projectFolder,classicalFile),'TextType','string');
[found,rows] = ismember(cnn.scenarioInfo.scenario_id,classic.scenario_id);
matched = found & abs(cnn.scenarioInfo.rpm-classic.rpm(rows))<1e-6 & ...
    abs(cnn.scenarioInfo.torque_Nm-classic.torque_Nm(rows))<1e-6;
scenarioInfo = cnn.scenarioInfo(matched,:);
rows = rows(matched);
actual = reconstructScenarios(cnn.X(9:11,:,:),cnn.windowInfo, ...
    scenarioInfo.scenario_id,cnn.configuration);
time = (0:size(actual,2)-1)/cnn.configuration.sampleRate;
coolantTerm = zeros(size(actual),'single');
fosterTerm = zeros(size(actual),'single');
convectionTerm = zeros(size(actual),'single');
Rth = [.006 .012 .020 .032];
tau = [1e-4 2e-3 .03 .5];
foster = zeros(size(time));
for branch = 1:numel(Rth)
    foster = foster+Rth(branch)*(1-exp(-time/tau(branch)));
end
for scenario = 1:height(scenarioInfo)
    row = rows(scenario);
    energy = [classic.A_S1_energy_J(row)+classic.A_S2_energy_J(row), ...
        classic.B_S1_energy_J(row)+classic.B_S2_energy_J(row), ...
        classic.C_S1_energy_J(row)+classic.C_S2_energy_J(row)];
    conduction = [classic.A_S1_mean_loss_W(row)+classic.A_S2_mean_loss_W(row), ...
        classic.B_S1_mean_loss_W(row)+classic.B_S2_mean_loss_W(row), ...
        classic.C_S1_mean_loss_W(row)+classic.C_S2_mean_loss_W(row)];
    % The half-bridge temperature node represents two separate switch
    % thermal paths; use mean per-switch loss, not summed leg loss.
    power = max(0,(conduction+energy/cnn.configuration.stopTime)/2);
    Rconv = 1/(classic.cooling_h(row)*0.01);
    convection = Rconv*(1-exp(-time/0.25));
    coolant = 1-exp(-time/0.5);
    for leg = 1:3
        initial = double(actual(leg,1,scenario));
        coolantTerm(leg,:,scenario) = single( ...
            (classic.coolant_C(row)-initial)*coolant);
        fosterTerm(leg,:,scenario) = single(power(leg)*foster);
        convectionTerm(leg,:,scenario) = single(power(leg)*convection);
    end
end

initialTemperature = actual(:,1,:);
uncalibrated = initialTemperature+coolantTerm+fosterTerm+convectionTerm;
trainMask = scenarioInfo.split=="train";
design = [reshape(double(coolantTerm(:,:,trainMask)),[],1), ...
    reshape(double(fosterTerm(:,:,trainMask)),[],1), ...
    reshape(double(convectionTerm(:,:,trainMask)),[],1)];
target = reshape(double(actual(:,:,trainMask)-initialTemperature(:,:,trainMask)),[],1);
calibrationCoefficients = lsqnonneg(design,target);
predicted = initialTemperature + ...
    calibrationCoefficients(1)*coolantTerm + ...
    calibrationCoefficients(2)*fosterTerm + ...
    calibrationCoefficients(3)*convectionTerm;
testMask = scenarioInfo.split=="test";
uncalibratedError = double(uncalibrated(:,:,testMask))-double(actual(:,:,testMask));
fprintf('Calibration [coolant foster convection] = %s\n', ...
    mat2str(calibrationCoefficients',5));
fprintf('Uncalibrated test RMSE = %.4f C\n',sqrt(mean(uncalibratedError.^2,'all')));
errorSignal = double(predicted)-double(actual);
scenarioRmse = squeeze(sqrt(mean(errorSignal.^2,[1 2])));
scenarioMae = squeeze(mean(abs(errorSignal),[1 2]));
labels = scenarioInfo.fault_class;
classes = unique(labels,'stable');
rmse_C = zeros(numel(classes),1);
mae_C = zeros(numel(classes),1);
for k = 1:numel(classes)
    mask = labels==classes(k) & testMask;
    rmse_C(k) = mean(scenarioRmse(mask));
    mae_C(k) = mean(scenarioMae(mask));
end
summary = table(classes,rmse_C,mae_C, ...
    'VariableNames',{'class','rmse_C','mae_C'});
testError = errorSignal(:,:,testMask);
summary = [summary;table("overall_test",sqrt(mean(testError.^2,'all')), ...
    mean(abs(testError),'all'),'VariableNames',summary.Properties.VariableNames)];
writetable(summary,fullfile(projectFolder,'paper_thermal_reduced_validation.csv'));
disp(summary);

figure('Color','w','Name','Reduced thermal validation');
tiledlayout(2,2,'Padding','compact','TileSpacing','compact');
for k = 1:numel(classes)
    nexttile;
    scenario = find(labels==classes(k) & testMask,1);
    plot(1e3*time,squeeze(actual(:,:,scenario))','LineWidth',1.1); hold on;
    plot(1e3*time,squeeze(predicted(:,:,scenario))','--','LineWidth',1.1);
    title(strrep(classes(k),'_',' ')); xlabel('Time (ms)'); ylabel('T_j (°C)');
    grid on;
end
exportgraphics(gcf,fullfile(projectFolder,'paper_thermal_reduced_validation.png'), ...
    'Resolution',200);
save(fullfile(projectFolder,'paper_thermal_reduced_validation.mat'), ...
    'actual','predicted','time','scenarioInfo','summary', ...
    'calibrationCoefficients','-v7.3');
save(fullfile(projectFolder,'paper_thermal_calibration.mat'), ...
    'calibrationCoefficients','-v7.3');
end

function scenarios = reconstructScenarios(X,windowInfo,scenarioIds,configuration)
windowSamples = size(X,2);
stepSamples = max(1,round((windowSamples-1)*(1-configuration.overlap)));
totalSamples = windowSamples+(configuration.windowsPerScenario-1)*stepSamples;
scenarios = zeros(size(X,1),totalSamples,numel(scenarioIds),'single');
for scenario = 1:numel(scenarioIds)
    rows = find(windowInfo.scenario_id==scenarioIds(scenario));
    [~,order] = sort(windowInfo.window_number(rows)); rows = rows(order);
    accumulator = zeros(size(X,1),totalSamples); count = zeros(1,totalSamples);
    for window = 1:numel(rows)
        indices = (window-1)*stepSamples+(1:windowSamples);
        accumulator(:,indices) = accumulator(:,indices)+double(X(:,:,rows(window)));
        count(indices) = count(indices)+1;
    end
    scenarios(:,:,scenario) = single(accumulator./count);
end
end
