function outputFolder = run_smoke()
%RUN_SMOKE Exercise the model and unified generator on eight scenarios.
startup;
outputFolder = begin_run('smoke');
config = default_config();
config.batchSize = 4;
config.useParallel = false;
manifest = fullfile(project_root(),'data','manifests','smoke_scenarios.csv');
data = generate_digital_twin_dataset(manifest,'smoke_fusion',config);
assert(size(data.electrical,3) == 8,'Smoke dataset is incomplete.');
assert(all(isfinite(data.physicsFeatures),'all'), ...
    'Smoke features contain nonfinite values.');
fprintf('Smoke simulation passed.\n');
end
