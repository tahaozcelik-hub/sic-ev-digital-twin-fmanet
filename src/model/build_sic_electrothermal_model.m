%% Build electro-thermal and fault-injectable SiC EV traction model
% Creates three thermally modeled SiC half-bridges from the detailed
% electrical model. The loss tables are derived from the Infineon
% FS03MR12A6MA1B datasheet at 600 V and 400 A test conditions.

clear; clc;

projectFolder = fullfile(project_root(),'models','simulink');
sourceFile = fullfile(projectFolder, 'SiC_EV_Traction_Model.slx');
outputFile = fullfile(projectFolder, 'SiC_EV_Electrothermal_Model.slx');
sourceModel = 'SiC_EV_Traction_Model';
outputModel = 'SiC_EV_Electrothermal_Model';
thermalExample = 'SinglePhaseHalfBridgeInverterThermalModel';

if ~isfile(sourceFile), error('Source model not found: %s', sourceFile); end
if isfile(outputFile)
    % The builder owns this generated target; rebuilding preserves sources.
    if bdIsLoaded(outputModel), close_system(outputModel, 0); end
    delete(outputFile);
end

oldFolder = pwd;
folderCleanup = onCleanup(@() cd(oldFolder));
cd(projectFolder);
initialize_drive_parameters;

load_system(sourceModel);
SinglePhaseHalfBridgeInverterThermalModel;
save_system(sourceModel, outputFile);
close_system(sourceModel, 0);
load_system(outputModel);

inverter = [outputModel '/Three-Phase Inverter'];

% Remove the six discrete electrical-detail switches and external diodes.
for k = 1:6
    deleteIfPresent([inverter '/Switch' num2str(k)]);
    deleteIfPresent([inverter '/D' num2str(k)]);
end
for k = 0:5
    suffix = suffixForIndex(k);
    deleteIfPresent([inverter '/From' suffix]);
    deleteIfPresent([inverter '/Goto' suffix]);
end
deleteIfPresent([inverter '/DC voltage sensor']);
deleteIfPresent([inverter '/DC current sensor']);
deleteIfPresent([inverter '/ C']);
removeDanglingLines(inverter);

% Insert a six-channel gate mask. Each step changes 1->0 at its configured
% fault time, so inf means healthy operation.
gBlock = [inverter '/G'];
demuxBlock = [inverter '/Demux'];
gLines = get_param(gBlock, 'LineHandles');
if gLines.Outport(1) ~= -1, delete_line(gLines.Outport(1)); end

add_block('simulink/Math Operations/Product', [inverter '/Gate Fault Mask'], ...
    'Position', [110 45 155 95], 'Multiplication', 'Element-wise(.*)');
add_block('simulink/Signal Routing/Mux', [inverter '/Fault Mask Mux'], ...
    'Position', [45 125 50 245], 'Inputs', '6');
for k = 1:6
    stepPath = [inverter '/Gate Mask ' num2str(k)];
    add_block('simulink/Sources/Step', stepPath, ...
        'Position', [5 110+35*k 35 130+35*k], ...
        'Time', sprintf('fault_gate_times(%d)', k), ...
        'Before', '1', 'After', '0', 'SampleTime', '0');
    add_line(inverter, ['Gate Mask ' num2str(k) '/1'], ...
        ['Fault Mask Mux/' num2str(k)], 'autorouting', 'on');
end
add_line(inverter, 'G/1', 'Gate Fault Mask/1', 'autorouting', 'on');
add_line(inverter, 'Fault Mask Mux/1', 'Gate Fault Mask/2', 'autorouting', 'on');
add_line(inverter, 'Gate Fault Mask/1', 'Demux/1', 'autorouting', 'on');

hbSource = find_system(thermalExample, 'LookUnderMasks', 'all', ...
    'FollowLinks', 'on', 'MaskType', 'Half-Bridge (Ideal, Switching)');
hbSource = hbSource{1};
convSource = [thermalExample '/Convective Heat Transfer'];
tempSource = [thermalExample '/Temperature Source'];
converterSource = [thermalExample '/Simulink-PS Converter'];
temperatureSensorSource = 'fl_lib/Thermal/Thermal Sensors/Temperature Sensor';
psToSimulinkSource = 'nesl_utility/PS-Simulink Converter';

phaseNames = {'A','B','C'};
for leg = 1:3
    y = 80 + (leg-1)*210;
    hb = [inverter '/SiC Half-Bridge ' phaseNames{leg}];
    gateMux = [inverter '/Gate Pair ' phaseNames{leg}];
    converter = [inverter '/Gate PS ' phaseNames{leg}];
    convection = [inverter '/Coolant Rth ' phaseNames{leg}];
    coolant = [inverter '/Coolant ' phaseNames{leg}];
    temperatureSensor = [inverter '/Junction Temperature ' phaseNames{leg}];
    temperatureConverter = [inverter '/Temperature C ' phaseNames{leg}];

    add_block(hbSource, hb, 'Position', [355 y 470 y+120]);
    add_block('simulink/Signal Routing/Mux', gateMux, ...
        'Position', [215 y+25 220 y+75], 'Inputs', '2');
    add_block(converterSource, converter, 'Position', [255 y+25 315 y+75]);
    add_block(convSource, convection, 'Position', [520 y+5 610 y+45]);
    add_block(tempSource, coolant, 'Position', [655 y+5 725 y+45]);
    add_block(temperatureSensorSource, temperatureSensor, ...
        'Position', [520 y+65 585 y+105], ...
        'temperature_measure', ...
            'foundation.enum.MeasurementReference.absolute');
    add_block(psToSimulinkSource, temperatureConverter, ...
        'Position', [625 y+65 700 y+105], ...
        'Unit', 'degC', 'AffineConversion', 'on');

    highGate = 2*leg-1;
    lowGate = 2*leg;
    gateNumbers = [highGate lowGate];
    for localGate = 1:2
        gateNumber = gateNumbers(localGate);
        delayName = ['Turn-On Delay ' num2str(gateNumber)];
        andName = ['Dead-Time Gate ' num2str(gateNumber)];
        add_block('simulink/Continuous/Transport Delay', ...
            [inverter '/' delayName], ...
            'Position', [120 y+15+35*localGate 170 y+35+35*localGate], ...
            'DelayTime', '4e-6', 'InitialOutput', '0');
        add_block('simulink/Math Operations/Product', ...
            [inverter '/' andName], ...
            'Position', [180 y+15+35*localGate 205 y+40+35*localGate], ...
            'Multiplication', 'Element-wise(.*)');
        add_line(inverter, ['Demux/' num2str(gateNumber)], ...
            [delayName '/1'], 'autorouting', 'on');
        add_line(inverter, ['Demux/' num2str(gateNumber)], ...
            [andName '/1'], 'autorouting', 'on');
        add_line(inverter, [delayName '/1'], [andName '/2'], ...
            'autorouting', 'on');
        add_line(inverter, [andName '/1'], ...
            ['Gate Pair ' phaseNames{leg} '/' num2str(localGate)], ...
            'autorouting', 'on');
    end
    add_line(inverter, ['Gate Pair ' phaseNames{leg} '/1'], ...
        ['Gate PS ' phaseNames{leg} '/1'], 'autorouting', 'on');

    converterPorts = get_param(converter, 'PortHandles');
    hbPorts = get_param(hb, 'PortHandles');
    convPorts = get_param(convection, 'PortHandles');
    coolantPorts = get_param(coolant, 'PortHandles');
    temperatureSensorPorts = get_param(temperatureSensor, 'PortHandles');
    temperatureConverterPorts = get_param(temperatureConverter, 'PortHandles');

    add_line(inverter, converterPorts.RConn(1), hbPorts.LConn(1), ...
        'autorouting', 'on');                 % gate pair
    add_line(inverter, hbPorts.LConn(2), convPorts.LConn(1), ...
        'autorouting', 'on');                 % thermal H
    add_line(inverter, convPorts.RConn(1), coolantPorts.LConn(1), ...
        'autorouting', 'on');                 % ideal coolant reservoir
    add_line(inverter, hbPorts.LConn(2), temperatureSensorPorts.LConn(1), ...
        'autorouting', 'on');                 % nonintrusive junction sensing
    add_line(inverter, temperatureSensorPorts.RConn(1), ...
        temperatureConverterPorts.LConn(1), 'autorouting', 'on');

    plusPort = physicalPorts([inverter '/+']);
    minusPort = physicalPorts([inverter '/-']);
    phasePort = physicalPorts([inverter '/' phaseNames{leg}]);
    add_line(inverter, hbPorts.LConn(3), plusPort(1), 'autorouting', 'on');
    add_line(inverter, hbPorts.RConn(2), minusPort(1), 'autorouting', 'on');
    add_line(inverter, hbPorts.RConn(1), phasePort(1), 'autorouting', 'on');

    % Datasheet-derived conduction and switching-loss tables.
    set_param(hb, ...
        'device_type', 'ee.enum.converters.switches.mosfet', ...
        'mosfet_Vth', '0.5', ...
        'mosfet_thermal_loss_option', ...
            'ee.enum.converters.thermalLossOption.tabulated2d', ...
        'mosfet_Tj', '[298.15 398.15 423.15]', ...
        'mosfet_Iout_data', '[0 50 100 200 400 600]', ...
        'mosfet_Von_data', ['sic_rds_scale * [0 .1375 .275 .55 1.10 1.65;' ...
                            '0 .20 .40 .80 1.60 2.40;' ...
                            '0 .2275 .455 .91 1.82 2.73]'], ...
        'mosfet_Tj_loss', '[298.15 398.15 423.15]', ...
        'mosfet_Iout_data_loss', '[0 50 100 200 400 600]', ...
        'mosfet_Eon_data', ['1e-3 * [0 2.0 4.2 9.0 19.48 30.2;' ...
                            '0 2.1 4.3 9.2 19.85 30.8;' ...
                            '0 2.1 4.4 9.3 20.16 31.2]'], ...
        'mosfet_Eoff_data', ['1e-3 * [0 1.8 3.7 7.8 17.61 27.3;' ...
                             '0 1.9 3.8 8.0 17.95 27.8;' ...
                             '0 1.9 3.9 8.1 18.21 28.2]'], ...
        'mosfet_Erec_data', ['1e-3 * [0 .15 .30 .65 1.40 2.2;' ...
                             '0 .42 .85 1.9 4.10 6.4;' ...
                             '0 .48 .98 2.2 4.70 7.3]'], ...
        'diode_param', 'ee.enum.include.yes', ...
        'diode_ModelType', 'ee.enum.converters.diodeModelType.pwl', ...
        'diode_Vf', '1.0', ...
        'diode_Ron', '0.003', ...
        'diode_Goff', '1e-5', ...
        'thermal_network_parameterization', ...
            'ee.enum.thermalNetworkTopology.foster', ...
        'thermal_mass_parameterization', ...
            'ee.enum.thermalNetwork.timeconstant', ...
        'Rth_Foster', '[.006 .012 .020 .032]', ...
        'thermal_time_constant_Foster', '[1e-4 2e-3 .03 .5]', ...
        'Tvec_initial_Foster', '[60 60 60 60]', ...
        'upperSwitchTemp_specify', 'on', ...
        'upperSwitchTemp_priority', 'High', 'upperSwitchTemp', '60', ...
        'lowerSwitchTemp_specify', 'on', ...
        'lowerSwitchTemp_priority', 'High', 'lowerSwitchTemp', '60', ...
        'upperDiodeTemp_specify', 'on', ...
        'upperDiodeTemp_priority', 'High', 'upperDiodeTemp', '60', ...
        'lowerDiodeTemp_specify', 'on', ...
        'lowerDiodeTemp_priority', 'High', 'lowerDiodeTemp', '60');
    set_param(convection, 'area', '0.01', ...
        'heat_tr_coeff', 'sic_cooling_h');
    set_param(coolant, 'temperature', 'sic_coolant_K');
end

% Hardware-like overtemperature protection: maximum of the three measured
% leg temperatures trips at 150 degC, and the Unit Delay feedback latches
% the trip until the simulation/controller is restarted.
add_block('simulink/Math Operations/MinMax', [inverter '/Maximum Junction Temperature'], ...
    'Position', [775 165 825 245], 'Function', 'max', 'Inputs', '3');
add_block('simulink/Logic and Bit Operations/Compare To Constant', ...
    [inverter '/Overtemperature Comparator'], ...
    'Position', [855 185 930 235], 'const', 'sic_trip_temperature_C', ...
    'relop', '>=');
add_block('simulink/Logic and Bit Operations/Logical Operator', ...
    [inverter '/Trip Latch OR'], 'Position', [965 180 1005 230], ...
    'Operator', 'OR', 'Inputs', '2');
add_block('simulink/Discrete/Unit Delay', [inverter '/Trip Memory'], ...
    'Position', [1035 180 1080 220], 'InitialCondition', '0', ...
    'SampleTime', 'Ts');
add_block('simulink/Logic and Bit Operations/Logical Operator', ...
    [inverter '/Gate Safe NOT'], 'Position', [1035 245 1080 285], ...
    'Operator', 'NOT');
add_block('simulink/Math Operations/Product', [inverter '/Thermal Trip Gate'], ...
    'Position', [180 40 225 90], 'Multiplication', 'Element-wise(.*)');
add_block('simulink/Sinks/To Workspace', [inverter '/Log Max Temperature'], ...
    'Position', [855 125 935 155], 'VariableName', ...
    'max_junction_temperature_C', 'SaveFormat', 'Timeseries');
add_block('simulink/Sinks/To Workspace', [inverter '/Log Thermal Trip'], ...
    'Position', [1100 180 1180 210], 'VariableName', ...
    'thermal_trip_latched', 'SaveFormat', 'Timeseries');

for leg = 1:3
    add_line(inverter, ['Temperature C ' phaseNames{leg} '/1'], ...
        ['Maximum Junction Temperature/' num2str(leg)], 'autorouting', 'on');
end
add_line(inverter, 'Maximum Junction Temperature/1', ...
    'Overtemperature Comparator/1', 'autorouting', 'on');
add_line(inverter, 'Maximum Junction Temperature/1', ...
    'Log Max Temperature/1', 'autorouting', 'on');
add_line(inverter, 'Overtemperature Comparator/1', 'Trip Latch OR/1', ...
    'autorouting', 'on');
add_line(inverter, 'Trip Memory/1', 'Trip Latch OR/2', 'autorouting', 'on');
add_line(inverter, 'Trip Latch OR/1', 'Trip Memory/1', 'autorouting', 'on');
add_line(inverter, 'Trip Memory/1', 'Gate Safe NOT/1', 'autorouting', 'on');
add_line(inverter, 'Trip Memory/1', 'Log Thermal Trip/1', 'autorouting', 'on');

gateMaskLines = get_param([inverter '/Gate Fault Mask'], 'LineHandles');
if gateMaskLines.Outport(1) ~= -1, delete_line(gateMaskLines.Outport(1)); end
add_line(inverter, 'Gate Fault Mask/1', 'Thermal Trip Gate/1', 'autorouting', 'on');
add_line(inverter, 'Gate Safe NOT/1', 'Thermal Trip Gate/2', 'autorouting', 'on');
add_line(inverter, 'Thermal Trip Gate/1', 'Demux/1', 'autorouting', 'on');

% Rebuild the DC-link capacitor on the clean common bus.
capacitorLibrary = find_system('ee_lib', 'LookUnderMasks', 'all', ...
    'FollowLinks', 'on', 'Name', 'Capacitor');
capacitorLibrary = capacitorLibrary{1};
dcCap = [inverter '/DC-Link Capacitor'];
add_block(capacitorLibrary, dcCap, 'Position', [770 315 825 375]);
set_param(dcCap, 'C', '1e-3');
capPorts = physicalPorts(dcCap);
plusPort = physicalPorts([inverter '/+']);
minusPort = physicalPorts([inverter '/-']);
add_line(inverter, capPorts(1), plusPort(1), 'autorouting', 'on');
add_line(inverter, capPorts(2), minusPort(1), 'autorouting', 'on');

set_param(outputModel, 'SimscapeLogType', 'all', ...
    'SimscapeLogName', 'simlog_electrothermal');
% The original example computes tsim from the base-workspace rpm0 inside
% InitFcn. SimulationInput variables are applied later in some retry paths,
% so keep the callback independent and set StopTime per scenario instead.
set_param(outputModel,'InitFcn','tsim = 0.05;','StopTime','tsim');
set_param(inverter, 'AttributesFormatString', ...
    ['Electro-thermal Infineon FS03MR12A6MA1B CoolSiC\n' ...
     '3x thermal half-bridge | gate/Rds/cooling fault injection']);

save_system(outputModel);
close_system(outputModel, 0);
close_system(thermalExample, 0);
fprintf('Created electro-thermal model: %s\n', outputFile);

function deleteIfPresent(path)
    if getSimulinkBlockHandle(path) ~= -1, delete_block(path); end
end

function suffix = suffixForIndex(index)
    if index == 0, suffix = ''; else, suffix = num2str(index); end
end

function ports = physicalPorts(block)
    handles = get_param(block, 'PortHandles');
    ports = [handles.LConn(:); handles.RConn(:)];
end

function removeDanglingLines(systemPath)
    lines = find_system(systemPath, 'FindAll', 'on', 'Type', 'line');
    for lineHandle = lines(:).'
        try
            source = get_param(lineHandle, 'SrcPortHandle');
            destinations = get_param(lineHandle, 'DstPortHandle');
        catch
            continue;
        end
        if source == -1 || isempty(destinations) || any(destinations == -1)
            try
                delete_line(lineHandle);
            catch
                % A parent segment can disappear when one of its branches is deleted.
            end
        end
    end
end
