function plan = buildfile
%BUILDFILE Tasks for local and continuous-integration checks.
plan = buildplan(localfunctions);
plan.DefaultTasks = "test";
plan("smoke").Dependencies = "test";
end

function testTask(~)
startup;
results = runtests(fullfile(project_root(),'tests'), ...
    'IncludeSubfolders',true);
assertSuccess(results);
end

function smokeTask(~)
run_smoke;
end
