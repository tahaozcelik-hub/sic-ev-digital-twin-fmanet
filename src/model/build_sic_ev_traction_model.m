%% Build an 800 V SiC EV traction model from the MathWorks HEV PMSM example
% Device: Infineon HybridPACK Drive CoolSiC FS03MR12A6MA1B (B6 six-pack)
% Datasheet-level values are applied to six N-Channel MOSFET blocks.

clear; clc;

projectFolder = fullfile(project_root(),'models','simulink');
baseFile = fullfile(projectFolder, 'HEVPMSMDriveTestHarness.slx');
outputFile = fullfile(projectFolder, 'SiC_EV_Traction_Model.slx');
baseModel = 'HEVPMSMDriveTestHarness';
outputModel = 'SiC_EV_Traction_Model';

if ~isfile(baseFile)
    error('Base model was not found: %s', baseFile);
end
if isfile(outputFile)
    error(['Output model already exists. Rename or remove it before rebuilding: ' ...
           '%s'], outputFile);
end

previousFolder = pwd;
cleanupFolder = onCleanup(@() cd(previousFolder));
cd(projectFolder);

load_system('ee_lib');
load_system(baseModel);
save_system(baseModel, outputFile);
close_system(baseModel, 0);
load_system(outputModel);

% 800 V nominal battery/DC-link architecture.
set_param([outputModel '/V Src'], 'dc_voltage', '800');

% Resolve the library block dynamically because the library path includes a
% line break in this MATLAB release.
mosfetMatches = find_system('ee_lib', 'LookUnderMasks', 'all', ...
    'FollowLinks', 'on', 'Name', 'N-Channel MOSFET');
if isempty(mosfetMatches)
    error('N-Channel MOSFET block was not found in ee_lib.');
end
mosfetLibraryBlock = mosfetMatches{1};

replaced = replace_block(outputModel, 'LookUnderMasks', 'all', ...
    'FollowLinks', 'on', 'MaskType', 'N-Channel IGBT', ...
    mosfetLibraryBlock, 'noprompt');
if numel(replaced) ~= 6
    error('Expected to replace six IGBTs, but replaced %d.', numel(replaced));
end

% FS03MR12A6MA1B values at the datasheet test points:
% 1200 V / 400 A, Rds(on)=2.75 mOhm typ. at 25 C and 4.00 mOhm at 125 C,
% Vgs(th)=4.4 V typ., Ciss=42.6 nF, Coss=1.86 nF, Crss=0.17 nF.
mosfets = find_system(outputModel, 'LookUnderMasks', 'all', ...
    'FollowLinks', 'on', 'MaskType', 'N-Channel MOSFET');
for k = 1:numel(mosfets)
    set_param(mosfets{k}, ...
        'parameterization', 'ee.enum.mosfet.parameterization.datasheet', ...
        'Rds', '2.75e-3', ...
        'Id', '400', ...
        'Vgs', '15', ...
        'Vth', '4.4', ...
        'C_param', 'ee.enum.mosfet.capacitanceParam.fixedciss', ...
        'C_iss', '42.6e3', ...        % pF
        'C_oss', '1.86e3', ...        % pF
        'C_rss', '170', ...           % pF
        'RD', '0.5e-3', ...
        'RS', '0.5e-3', ...
        'LeadRd', '0.23e-3', ...      % module/interconnect estimate
        'LeadRs', '0.23e-3', ...
        'LD', '5', ...                % nH; module total is specified <10 nH
        'LS', '5', ...
        'prmDatasheet', 'ee.enum.temperatureParameterization.simulation', ...
        'Rds_T2', '4.00e-3', ...
        'Tmeas', '25', ...
        'Tmeas2', '125', ...
        'TdeviceDatasheet', '60', ...
        'Di_param', 'ee.enum.mosfet.diodeParam.no');
end

% Automotive SiC gate drive: -5/+15 V and 5.1 ohm test resistance.
gateDrivers = find_system(outputModel, 'LookUnderMasks', 'all', ...
    'FollowLinks', 'on', 'MaskType', 'Gate Driver');
for k = 1:numel(gateDrivers)
    set_param(gateDrivers{k}, 'vHigh', '15', 'vLow', '-5', ...
        'rHigh', '5.1', 'rLow', '5.1', 'tRise', '79', 'tFall', '64');
end

% External antiparallel blocks approximate the module's SiC body diode at
% 400 A: 4.42 V typical forward drop and 11.2 uC recovered charge.
diodes = find_system([outputModel '/Three-Phase Inverter'], ...
    'LookUnderMasks', 'all', 'FollowLinks', 'on', 'MaskType', 'Diode');
for k = 1:numel(diodes)
    set_param(diodes{k}, 'Vf', '3.0', 'Ron', '3.55e-3', ...
        'Qrr', '11.2', 'Tmeas', '25'); % 11.2 s*uA = 11.2 microcoulomb
end

% Make the changed technology and operating point visible in the diagram.
set_param(outputModel, 'ModelBrowserVisibility', 'on');
set_param([outputModel '/Three-Phase Inverter'], ...
    'AttributesFormatString', ['Infineon FS03MR12A6MA1B CoolSiC\n' ...
    '1200 V / 400 A B6 module | 800 V DC | 15 kHz PWM']);

save_system(outputModel);
close_system(outputModel, 0);

fprintf('Created: %s\n', outputFile);
fprintf('Replaced MOSFETs: %d | Gate drivers: %d | Body diodes: %d\n', ...
    numel(mosfets), numel(gateDrivers), numel(diodes));
