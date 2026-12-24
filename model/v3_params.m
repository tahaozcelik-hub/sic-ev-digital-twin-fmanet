%% v3_params  Workspace parameters of the corrected (v3) SiC EV benchmark.
% Every scenario variable has a nominal default here; dataset generation
% overrides them per run through Simulink.SimulationInput.setVariable.
% Device data: Infineon FS03MR12A6MA1B datasheet, Rev. 1.00 (2021-03-23).

%% PMSM (FEM-parameterized, ideal sinusoidal flux data; MathWorks harness)
dev = v3_device_data();
PM = dev.PM; N = dev.N; Ld = dev.Ld; Lq = dev.Lq; L0 = dev.L0; Rs = dev.Rs;
idVec = linspace(-250,250,5);
iqVec = idVec;
xVec = pi/180*linspace(0,360/N,180/N+1);
[~,TorqueMatrix,dfluxAdiaMatrix,dfluxAdibMatrix,dfluxAdicMatrix,dfluxAdxMatrix] = ...
    ee_generateIdealPMSMfluxData(PM,Ld,Lq,L0,idVec,iqVec,xVec);

%% Control
Ts   = 2e-6;            % retained for the enable step of the harness (s)
fsw  = 15e3;            % PWM carrier frequency (Hz)
fc   = 2*fsw;           % control rate: double update at carrier extrema (Hz)
Tsc  = 1/fc;            % must be updated together with fsw
ctrl_bw_hz = 1000;      % current-loop crossover frequency (Hz)
ctrl_bwi_hz = 100;      % PI corner frequency (Hz)
Imax = 230;             % assumed maximum stator current, peak (A)
Tmax = 1.5*N*PM*Imax;
fnom = 140;
rpm_nom = 60*fnom/N;
omegam_nom = 2*pi*fnom/N;
Pmax = omegam_nom*Tmax;

%% Operating point and dc link
rpm0     = 1500;        % shaft speed command (r/min)
torque0  = 55;          % load torque (N*m); negative = regenerative braking
vdc0     = 800;         % battery open-circuit voltage (V)
dc_R     = 0.02;        % battery + busbar series resistance (Ohm)
ctrl_vdc = 800;         % dc-link voltage used by the modulator (measured value)
% Speed-regulator integrator preset: load torque plus iron-loss torque.
spd_int0 = torque0 + v3_iron_torque(rpm0);

%% SiC MOSFET data (see v3_device_data)
sic_TjR_tbl = dev.TjR_tbl; sic_I_tbl = dev.I_tbl; sic_Von_tbl = dev.Von_tbl;
sic_Voff = dev.Voff; sic_Tj_tbl = dev.Tj_tbl;
sic_Eon_tbl = dev.Eon_tbl; sic_Eoff_tbl = dev.Eoff_tbl; sic_Erec_tbl = dev.Erec_tbl;
sic_Ezero_tbl = zeros(size(sic_Eon_tbl));   % block-internal switching loss off
sic_Goff = dev.Goff; sic_diode_Vf = dev.diode_Vf; sic_diode_Ron = dev.diode_Ron;
sic_rds_scale = [1 1 1];   % on-resistance multiplier per leg (A,B,C)

sic_dead_time = 1e-6;      % interlock dead time (s)

%% Thermal network per switch position
% Cauer ladder equivalent to the datasheet junction-to-fluid Foster fit at
% 10 dm^3/min; the two coolant-side resistances follow the datasheet
% RthJF(flow) characteristic (see v3_thermal_network).
th_flow_nom = 10;                              % dm^3/min
[th_Rrow,th_C] = v3_thermal_network(th_flow_nom);
th_R = repmat(th_Rrow,6,1);                    % rows: [Au Al Bu Bl Cu Cl]
sic_coolant_K = 333.15;                        % coolant inlet temperature (K)
th_Tfluid = sic_coolant_K*ones(1,6);           % local fluid temperature (K)
th_T0 = sic_coolant_K*ones(6,4);               % [junction n2 n3 n4] (K)

%% Faults and protection
fault_gate_times = 1e9*ones(1,6); % onset time per gate [S1..S6] (s)
fault_period = 1e-3;              % intermittent gate-fault repetition period (s)
fault_duty   = 1;                 % fraction of the period with the gate blocked
sic_trip_temperature_C = 175;     % latched overtemperature trip (degC)
