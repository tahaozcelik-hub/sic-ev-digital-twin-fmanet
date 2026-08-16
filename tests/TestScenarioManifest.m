classdef TestScenarioManifest < matlab.unittest.TestCase
    methods (TestClassSetup)
        function configureRepository(~)
            addpath(fileparts(fileparts(mfilename('fullpath'))));
            startup;
        end
    end
    methods (Test)
        function fullPopulationIsBalanced(testCase)
            root = project_root();
            development = validate_scenario_manifest(readtable(fullfile(root, ...
                'data','manifests','development_scenarios.csv'), ...
                'TextType','string'));
            blind = validate_scenario_manifest(readtable(fullfile(root, ...
                'data','manifests','blind_scenarios.csv'),'TextType','string'));
            testCase.verifyEqual(height(development),1000);
            testCase.verifyEqual(height(blind),400);
            testCase.verifyEqual(groupcounts(categorical(development.fault_class)), ...
                250*ones(4,1));
            testCase.verifyEqual(groupcounts(categorical(blind.fault_class)), ...
                100*ones(4,1));
            testCase.verifyTrue(all(blind.split == "blind"));
        end

        function smokePopulationHasTwoCasesPerClass(testCase)
            manifest = readtable(fullfile(project_root(),'data','manifests', ...
                'smoke_scenarios.csv'),'TextType','string');
            manifest = validate_scenario_manifest(manifest);
            testCase.verifyEqual(height(manifest),8);
            testCase.verifyEqual(groupcounts(categorical(manifest.fault_class)), ...
                2*ones(4,1));
        end

        function duplicateIdsAreRejected(testCase)
            manifest = readtable(fullfile(project_root(),'data','manifests', ...
                'smoke_scenarios.csv'),'TextType','string');
            manifest.scenario_id(2) = manifest.scenario_id(1);
            testCase.verifyError(@() validate_scenario_manifest(manifest), ...
                'SiCEV:ManifestId');
        end
    end
end
