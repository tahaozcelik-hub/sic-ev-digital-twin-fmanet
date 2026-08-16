classdef TestProjectStructure < matlab.unittest.TestCase
    methods (TestClassSetup)
        function configureRepository(~)
            addpath(fileparts(fileparts(mfilename('fullpath'))));
            startup;
        end
    end
    methods (Test)
        function requiredAssetsExist(testCase)
            root = project_root();
            required = {
                'models/simulink/SiC_EV_Electrothermal_Model.slx'
                'models/simulink/SiC_EV_Traction_Model.slx'
                'data/manifests/development_scenarios.csv'
                'data/manifests/blind_scenarios.csv'
                'data/release_manifest.csv'
                'src/data/generate_digital_twin_dataset.m'
                'src/models/train_fault_mechanism_aware_network.m'};
            for index = 1:numel(required)
                testCase.verifyTrue(isfile(fullfile(root,required{index})), ...
                    required{index});
            end
        end

        function registryMatchesManifest(testCase)
            root = project_root();
            registry = jsondecode(fileread(fullfile(root,'data','registry.json')));
            manifest = readtable(fullfile(root,'data','release_manifest.csv'));
            testCase.verifyEqual(registry.asset_count,height(manifest));
            testCase.verifyEqual(registry.unpacked_bytes,sum(manifest.bytes));
        end
    end
end
