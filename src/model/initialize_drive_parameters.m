function parameters = initialize_drive_parameters()
%INITIALIZE_DRIVE_PARAMETERS Define the PMSM drive and fault parameters.
parameters = struct;
parameters.PM = 0.1;
parameters.N = 6;
parameters.Ld = 2e-4;
parameters.Lq = 2e-4;
parameters.L0 = 1.8e-4;
parameters.Rs = 0.013;
parameters.idVec = linspace(-250,250,5);
parameters.iqVec = parameters.idVec;
parameters.xVec = pi/180*linspace(0,360/parameters.N, ...
    180/parameters.N+1);
[~,parameters.TorqueMatrix,parameters.dfluxAdiaMatrix, ...
    parameters.dfluxAdibMatrix,parameters.dfluxAdicMatrix, ...
    parameters.dfluxAdxMatrix] = ee_generateIdealPMSMfluxData( ...
    parameters.PM,parameters.Ld,parameters.Lq,parameters.L0, ...
    parameters.idVec,parameters.iqVec,parameters.xVec);
parameters.Ts = 2e-6;
parameters.fsw = 15e3;
parameters.fc = parameters.fsw*10;
parameters.Tsc = 1/parameters.fc;
parameters.Imax = 230;
parameters.Tmax = 1.5*parameters.N*parameters.PM*parameters.Imax;
parameters.fnom = 140;
parameters.rpm_nom = 60*parameters.fnom/parameters.N;
parameters.omegam_nom = 2*pi*parameters.fnom/parameters.N;
parameters.Pmax = parameters.omegam_nom*parameters.Tmax;
parameters.rpm0 = 1500;
parameters.torque0 = 55;
parameters.sic_rds_scale = 1;
parameters.sic_cooling_h = 3333;
parameters.sic_coolant_K = 333.15;
parameters.fault_gate_times = 1e9*ones(1,6);
parameters.sic_trip_temperature_C = 150;

if nargout == 0
    names = fieldnames(parameters);
    for index = 1:numel(names)
        assignin('base',names{index},parameters.(names{index}));
    end
end
end
