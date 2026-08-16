classdef TestDiagnosticFeatures < matlab.unittest.TestCase
    methods (TestClassSetup)
        function configureRepository(~)
            addpath(fileparts(fileparts(mfilename('fullpath'))));
            startup;
        end
    end
    methods (Test)
        function outputIsFiniteAndScenarioLevel(testCase)
            samples = 200;
            time = linspace(0,2*pi,samples);
            phase = [sin(time);sin(time-2*pi/3);sin(time+2*pi/3)];
            voltage = 200*[sin(time+0.1);sin(time-2*pi/3+0.1); ...
                sin(time+2*pi/3+0.1)];
            electrical = repmat(reshape([50*phase;voltage; ...
                100*ones(1,samples);40*ones(1,samples)],8,samples,1), ...
                1,1,2);
            thermal = zeros(3,21,2);
            thermal(:,:,1) = repmat(linspace(60,65,21),3,1);
            thermal(:,:,2) = repmat(linspace(60,68,21),3,1);
            featureNames = ["A_S1_energy_J";"A_S2_energy_J"; ...
                "B_S1_energy_J";"B_S2_energy_J";"C_S1_energy_J"; ...
                "C_S2_energy_J";"A_S1_mean_loss_W"; ...
                "A_S2_mean_loss_W";"B_S1_mean_loss_W"; ...
                "B_S2_mean_loss_W";"C_S1_mean_loss_W"; ...
                "C_S2_mean_loss_W"];
            physics = repmat([0.01*ones(1,6) 12*ones(1,6)],2,1);
            config = struct('electricalDuration',0.009, ...
                'thermalDuration',0.1);
            [diagnostics,names] = compute_fault_diagnostic_features( ...
                electrical,thermal,physics,featureNames,config);
            testCase.verifySize(diagnostics,[2 18]);
            testCase.verifyNumElements(names,18);
            testCase.verifyTrue(all(isfinite(diagnostics),'all'));
        end
    end
end
