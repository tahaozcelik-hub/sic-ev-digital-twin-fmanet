function normalize_model_callbacks()
%NORMALIZE_MODEL_CALLBACKS Bind distributed models to repository setup code.
startup;
modelFolder = fullfile(project_root(),'models','simulink');
oldFolder = pwd;
cleanup = onCleanup(@() cd(oldFolder)); %#ok<NASGU>
cd(modelFolder);
models = ["SiC_EV_Traction_Model","SiC_EV_Electrothermal_Model"];
for model = models
    load_system(model);
    set_param(model,'PostLoadFcn','initialize_drive_parameters;');
    if model == "SiC_EV_Electrothermal_Model"
        set_param(model,'InitFcn','tsim = 0.05;','StopTime','tsim');
    end
    save_system(model);
    close_system(model,0);
end
end
