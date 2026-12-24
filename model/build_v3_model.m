function build_v3_model()
%BUILD_V3_MODEL Create the corrected v3 benchmark model from the v1 model.
% The v1 file is only read. Changes:
%   * datasheet conduction and switching-energy tables as workspace
%     variables; the switching-loss heat is computed from the tables
%     (600-V data scaled to the dc-link voltage) and injected explicitly,
%     because the library block does not transfer it to the thermal port
%     in an energy-consistent way
%   * device-level thermal ports with an explicit Cauer ladder per switch
%     (datasheet Zth), flow-dependent coolant-side resistances, per-device
%     fluid temperature, consistent initial temperatures
%   * overtemperature trip on the hottest of the six junctions
%   * battery voltage / series resistance as variables, precharged dc link
%   * double-update digital current control (2*fsw) with pole-zero tuned PI
%     regulators, one-sample computation delay, carrier-based SVPWM with
%     exact (zero-crossing located) edges and a programmable dead time
%   * gate-open onset time and intermittent blocking
%   * logging of the controller voltage references
here = fileparts(mfilename('fullpath'));
v1Folder = fileparts(fileparts(here));
srcFile = fullfile(v1Folder,'SiC_EV_Electrothermal_Model.slx');
if ~isfile(srcFile), srcFile = fullfile(here,'source','SiC_EV_Electrothermal_Model.slx'); end   % repository layout
srcModel = 'SiC_EV_Electrothermal_Model';
dstModel = 'SiC_EV_ET_v3';
dstFile = fullfile(here,[dstModel '.slx']);
if bdIsLoaded(dstModel), close_system(dstModel,0); end
if bdIsLoaded(srcModel), close_system(srcModel,0); end
if isfile(dstFile), delete(dstFile); end
oldFolder = pwd; cleanup = onCleanup(@() cd(oldFolder)); cd(here);
evalin('base','v3_params');
copyfile(srcFile,dstFile);      % the v1 file itself is never opened
warnState = warning('off','all');
load_system(dstFile);
warning(warnState);
model = dstModel;
set_param(model,'PreLoadFcn','','PostLoadFcn','v3_params','InitFcn','', ...
    'StopTime','0.05');
inv = [model '/Three-Phase Inverter'];
legs = 'ABC';
load_system('fl_lib');

%% ---- dc side --------------------------------------------------------------
set_param([model '/V Src'],'dc_voltage','vdc0');
set_param([model '/R'],'R','dc_R');
set_param([inv '/DC-Link Capacitor'],'vc_specify','on','vc_priority','High', ...
    'vc','vdc0');

%% ---- controller -------------------------------------------------------------
ctrl = [model '/PMSM Controller'];
for name = {'ZOH i','ZOH meas','ZOH rpm'}
    set_param([model '/' name{1}],'SampleTime','Tsc');
end
bypassBlock([model '/Computational Delay']);
for name = {'d-axis current PI','q-axis current PI'}
    set_param([ctrl '/Feedback control/' name{1}], ...
        'P','2*pi*ctrl_bw_hz*Ld','I','2*pi*ctrl_bw_hz*Ld*2*pi*ctrl_bwi_hz', ...
        'UpperSaturationLimit','ctrl_vdc/sqrt(3)', ...
        'LowerSaturationLimit','-ctrl_vdc/sqrt(3)');
end
set_param([ctrl '/Feedback control/PI Controller'], ...
    'InitialConditionForIntegrator','spd_int0');
buildModulator(ctrl);

%% ---- remove the v1 thermal layer ---------------------------------------
tempSensorTemplate = [model '/v3_template_sensor'];
tempConvTemplate = [model '/v3_template_conv'];
add_block([inv '/Junction Temperature A'],tempSensorTemplate);
add_block([inv '/Temperature C A'],tempConvTemplate);
for leg = legs
    for name = {'Coolant ','Coolant Rth ','Junction Temperature ','Temperature C '}
        unhook([inv '/' name{1} leg]);
        delete_block([inv '/' name{1} leg]);
    end
    unhook([inv '/SiC Half-Bridge ' leg]);
end
unhook([inv '/DC-Link Capacitor']);
% The dead time is generated in the modulator; remove the v1 delay chain.
for g = 1:6
    for name = {'Turn-On Delay ','Dead-Time Gate '}
        unhook([inv '/' name{1} num2str(g)]);
        delete_block([inv '/' name{1} num2str(g)]);
    end
end
removeDanglingLines(inv);
for g = 1:6
    add_line(inv,['Demux/' num2str(g)], ...
        sprintf('Gate Pair %s/%d',legs(ceil(g/2)),2-mod(g,2)),'autorouting','on');
end

%% ---- half-bridges -------------------------------------------------------
for k = 1:3
    leg = legs(k);
    hb = [inv '/SiC Half-Bridge ' leg];
    set_param(hb, ...
        'Voff','sic_Voff', ...
        'mosfet_Tj','sic_TjR_tbl', ...
        'mosfet_Iout_data','sic_I_tbl', ...
        'mosfet_Von_data',sprintf('sic_rds_scale(%d)*sic_Von_tbl',k), ...
        'mosfet_Tj_loss','sic_Tj_tbl', ...
        'mosfet_Iout_data_loss','sic_I_tbl', ...
        'mosfet_Eon_data','sic_Ezero_tbl', ...   % switching heat is injected
        'mosfet_Eoff_data','sic_Ezero_tbl', ...  % explicitly (buildSwitchingLoss)
        'mosfet_Erec_data','sic_Ezero_tbl', ...
        'Goff','sic_Goff','diode_Goff','sic_Goff', ...
        'diode_Vf','sic_diode_Vf','diode_Ron','sic_diode_Ron', ...
        'separateThermalPort','true', ...
        'thermal_network_parameterization', ...
            'ee.enum.thermalNetworkTopology.external', ...
        'junction_thermal_mass','th_C(1)/3');
    % NOTE: with one shared thermal port per switch, this library block behaves
    % as if the junction node carried three times the entered thermal mass
    % (step-response identification, src/v3_validate_thermal.m: 1.00-1.03 J/K
    % for an entry of 0.335 J/K). The entry is therefore th_C(1)/3, so that the
    % junction node has the capacitance C1 of the Cauer ladder.
    up = 2*k-1; lo = 2*k;
    setIfPresent(hb,'upperSwitchTemp',sprintf('th_T0(%d,1)-273.15',up));
    setIfPresent(hb,'lowerSwitchTemp',sprintf('th_T0(%d,1)-273.15',lo));
    setIfPresent(hb,'junction_temperature_specify','off');
end

%% ---- electrical reconnection ---------------------------------------------
plusPort = physicalPorts([inv '/+']);
minusPort = physicalPorts([inv '/-']);
for k = 1:3
    leg = legs(k);
    hbPorts = get_param([inv '/SiC Half-Bridge ' leg],'PortHandles');
    gatePorts = get_param([inv '/Gate PS ' leg],'PortHandles');
    phasePort = physicalPorts([inv '/' leg]);
    add_line(inv,gatePorts.RConn(1),hbPorts.LConn(2),'autorouting','on');
    add_line(inv,hbPorts.LConn(4),plusPort(1),'autorouting','on');
    add_line(inv,hbPorts.RConn(2),minusPort(1),'autorouting','on');
    add_line(inv,hbPorts.RConn(1),phasePort(1),'autorouting','on');
end
capPorts = physicalPorts([inv '/DC-Link Capacitor']);
add_line(inv,capPorts(1),plusPort(1),'autorouting','on');
add_line(inv,capPorts(2),minusPort(1),'autorouting','on');

%% ---- device-level thermal network ----------------------------------------
% junction (C1, inside the half-bridge) -R1- n2 -R2- n3 -R3- n4 -R4- fluid
massLib = 'fl_lib/Thermal/Thermal Elements/Thermal Mass';
resLib = 'fl_lib/Thermal/Thermal Elements/Thermal Resistance';
srcLib = 'fl_lib/Thermal/Thermal Sources/Temperature Source';
set_param([inv '/Maximum Junction Temperature'],'Inputs','6');
set_param([inv '/Trip Memory'],'SampleTime','Tsc');
junctionPort = zeros(1,6); tags = cell(1,6);
for d = 1:6
    k = ceil(d/2); leg = legs(k);
    % half-bridge thermal ports: LConn1 = upper device, LConn3 = lower device
    if mod(d,2)==1, tag = [leg 'u']; hIndex = 1; else, tag = [leg 'l']; hIndex = 3; end
    x0 = 1100; y0 = 60+140*(d-1);
    hbPorts = get_param([inv '/SiC Half-Bridge ' leg],'PortHandles');
    junction = hbPorts.LConn(hIndex);
    junctionPort(d) = junction; tags{d} = tag;
    previous = junction;
    for stage = 1:3
        r = [inv '/Rth' num2str(stage) ' ' tag];
        add_block(resLib,r,'Position',[x0+110*(stage-1) y0 x0+110*(stage-1)+50 y0+30], ...
            'resistance',sprintf('th_R(%d,%d)',d,stage));
        rp = get_param(r,'PortHandles');
        add_line(inv,previous,rp.LConn(1),'autorouting','on');
        massBlock = [inv '/Cth' num2str(stage+1) ' ' tag];
        add_block(massLib,massBlock, ...
            'Position',[x0+110*(stage-1)+60 y0+50 x0+110*(stage-1)+100 y0+90], ...
            'mass',sprintf('th_C(%d)',stage+1),'sp_heat','1', ...
            'T_specify','on','T_priority','High', ...
            'T',sprintf('th_T0(%d,%d)',d,stage+1));
        massPorts = get_param(massBlock,'PortHandles');
        add_line(inv,rp.RConn(1),massPorts.LConn(1),'autorouting','on');
        previous = rp.RConn(1);
    end
    c = [inv '/Conv ' tag];
    add_block(resLib,c,'Position',[x0+350 y0 x0+400 y0+30], ...
        'resistance',sprintf('th_R(%d,4)',d));
    cp = get_param(c,'PortHandles');
    add_line(inv,previous,cp.LConn(1),'autorouting','on');
    f = [inv '/Fluid ' tag];
    add_block(srcLib,f,'Position',[x0+440 y0 x0+490 y0+40], ...
        'temperature',sprintf('th_Tfluid(%d)',d));
    fp = physicalPorts(f);
    add_line(inv,cp.RConn(1),fp(1),'autorouting','on');
    % junction temperature measurement for the protection logic
    s = [inv '/Tj Sensor ' tag]; q = [inv '/Tj degC ' tag];
    add_block(tempSensorTemplate,s,'Position',[x0-200 y0+60 x0-150 y0+100]);
    add_block(tempConvTemplate,q,'Position',[x0-120 y0+60 x0-60 y0+100]);
    sp = get_param(s,'PortHandles'); qp = get_param(q,'PortHandles');
    add_line(inv,junction,sp.LConn(1),'autorouting','on');
    add_line(inv,sp.RConn(1),qp.LConn(1),'autorouting','on');
    add_line(inv,['Tj degC ' tag '/1'], ...
        ['Maximum Junction Temperature/' num2str(d)],'autorouting','on');
end
delete_block(tempSensorTemplate); delete_block(tempConvTemplate);

%% ---- gate-fault supervisor: onset time and intermittent blocking ----------
add_block('simulink/Signal Routing/Goto',[model '/Goto iabc'],'GotoTag','iabc_meas', ...
    'TagVisibility','global','Position',[400 20 470 40]);
add_line(model,'ZOH i/1','Goto iabc/1','autorouting','on');
for g = 1:6
    set_param([inv '/Gate Mask ' num2str(g)],'Before','0','After','1', ...
        'Time',sprintf('fault_gate_times(%d)',g));
end
lh = get_param([inv '/Fault Mask Mux'],'LineHandles');
if lh.Outport(1) ~= -1, delete_line(lh.Outport(1)); end
add_block('simulink/Sources/Clock',[inv '/Fault Clock'],'Position',[20 420 40 440]);
add_block('simulink/Sources/Constant',[inv '/Fault Period'], ...
    'Value','fault_period','Position',[20 460 60 480]);
add_block('simulink/Math Operations/Math Function',[inv '/Fault Phase'], ...
    'Operator','mod','Position',[80 425 110 475]);
add_block('simulink/Sources/Constant',[inv '/Fault On Time'], ...
    'Value','fault_duty*fault_period','Position',[80 500 150 520]);
add_block('simulink/Logic and Bit Operations/Relational Operator', ...
    [inv '/Fault Blocking'],'Operator','<','Position',[170 440 200 500]);
add_block('simulink/Signal Attributes/Data Type Conversion', ...
    [inv '/Fault Blocking Double'],'OutDataTypeStr','double', ...
    'Position',[220 455 270 485]);
add_block('simulink/Math Operations/Product',[inv '/Fault Active'], ...
    'Position',[300 380 330 430]);
add_block('simulink/Sources/Constant',[inv '/Fault One'],'Value','1', ...
    'Position',[300 330 330 350]);
add_block('simulink/Math Operations/Sum',[inv '/Fault Mask Invert'], ...
    'Inputs','+-','Position',[360 340 380 400]);
add_line(inv,'Fault Clock/1','Fault Phase/1','autorouting','on');
add_line(inv,'Fault Period/1','Fault Phase/2','autorouting','on');
add_line(inv,'Fault Phase/1','Fault Blocking/1','autorouting','on');
add_line(inv,'Fault On Time/1','Fault Blocking/2','autorouting','on');
add_line(inv,'Fault Blocking/1','Fault Blocking Double/1','autorouting','on');
add_line(inv,'Fault Mask Mux/1','Fault Active/1','autorouting','on');
add_line(inv,'Fault Blocking Double/1','Fault Active/2','autorouting','on');
add_line(inv,'Fault One/1','Fault Mask Invert/1','autorouting','on');
add_line(inv,'Fault Active/1','Fault Mask Invert/2','autorouting','on');
add_line(inv,'Fault Mask Invert/1','Gate Fault Mask/2','autorouting','on');

buildSwitchingLoss(inv,junctionPort,tags);

set_param(inv,'AttributesFormatString', ...
    ['v3: FS03MR12A6MA1B-class loss tables | six junctions with Cauer ' ...
     'ladders | gate / Rds / cooling fault injection']);
% log only the blocks that the generator reads (memory per worker)
keep = [{[model '/FEM-Parameterized PMSM'],[model '/Current Sensor'],[model '/V Src'], ...
    [inv '/DC-Link Capacitor']}, ...
    arrayfun(@(c) [inv '/SiC Half-Bridge ' c],legs,'UniformOutput',false)];
for d = 1:6
    for stage = 2:4, keep{end+1} = sprintf('%s/Cth%d %s',inv,stage,tags{d}); end %#ok<AGROW>
    keep{end+1} = [inv '/Rth1 ' tags{d}]; %#ok<AGROW>
end
for k = 1:numel(keep), set_param(keep{k},'LogSimulationData','on'); end
set_param(model,'SimscapeLogType','local','SimscapeLogName','simlog_v3', ...
    'SimscapeLogDecimation',1,'SimscapeLogLimitData','off');
save_system(model);
close_system(model,0);
fprintf('Created %s\n',dstFile);
end

function buildModulator(ctrl)
% Carrier-based SVPWM with regular (peak/valley) sampling. The carrier is a
% continuous triangle whose extrema coincide with the control sample hits,
% and the comparators use zero-crossing detection, so the gate edges are
% not quantized. A dead band of +-2*fsw*sic_dead_time around the carrier
% blanks both devices of a leg for sic_dead_time at every commutation.
for name = {'Modulator','Vdc','Terminator'}
    unhook([ctrl '/' name{1}]); delete_block([ctrl '/' name{1}]);
end
removeDanglingLines(ctrl);
m = [ctrl '/SVPWM'];
add_block('built-in/Subsystem',m,'Position',[560 150 660 210]);
B = @(lib,name,varargin) add_block(lib,[m '/' name],varargin{:});
B('built-in/Inport','vabc','Position',[20 100 50 114]);
B('simulink/Discrete/Unit Delay','Update Delay','SampleTime','Tsc', ...
    'InitialCondition','0','Position',[80 90 115 125]);
B('simulink/Math Operations/MinMax','Vmax','Function','max','Inputs','1', ...
    'Position',[150 30 180 60]);
B('simulink/Math Operations/MinMax','Vmin','Function','min','Inputs','1', ...
    'Position',[150 150 180 180]);
B('simulink/Math Operations/Sum','Vsum','Inputs','++','Position',[210 95 230 115]);
B('simulink/Math Operations/Gain','Zero Sequence','Gain','-0.5', ...
    'Position',[250 90 290 120]);
B('simulink/Math Operations/Sum','Add Zero Sequence','Inputs','++', ...
    'Position',[320 95 340 115]);
B('simulink/Math Operations/Gain','Normalize','Gain','2/ctrl_vdc', ...
    'Position',[360 90 410 120]);
B('simulink/Discontinuities/Saturation','Limit','UpperLimit','1', ...
    'LowerLimit','-1','Position',[430 90 460 120]);
B('simulink/Sources/Clock','Clock','Position',[150 240 170 260]);
B('simulink/Math Operations/Gain','Carrier Angle','Gain','2*pi*fsw', ...
    'Position',[200 235 260 265]);
B('simulink/Math Operations/Trigonometric Function','Cos','Operator','cos', ...
    'Position',[280 235 310 265]);
B('simulink/Math Operations/Trigonometric Function','Asin','Operator','asin', ...
    'Position',[330 235 360 265]);
B('simulink/Math Operations/Gain','Carrier','Gain','2/pi', ...
    'Position',[380 235 420 265]);
B('simulink/Math Operations/Sum','Error','Inputs','+-','Position',[490 95 510 115]);
B('simulink/Logic and Bit Operations/Compare To Constant','Upper On', ...
    'relop','>','const','2*fsw*sic_dead_time','ZeroCross','on', ...
    'Position',[540 60 590 90]);
B('simulink/Logic and Bit Operations/Compare To Constant','Lower On', ...
    'relop','<','const','-2*fsw*sic_dead_time','ZeroCross','on', ...
    'Position',[540 130 590 160]);
B('simulink/Signal Attributes/Data Type Conversion','Upper Double', ...
    'OutDataTypeStr','double','Position',[610 60 660 90]);
B('simulink/Signal Attributes/Data Type Conversion','Lower Double', ...
    'OutDataTypeStr','double','Position',[610 130 660 160]);
B('simulink/Signal Routing/Mux','Gate Mux','Inputs','2','Position',[690 60 695 160]);
B('simulink/Signal Routing/Selector','Gate Order','InputPortWidth','6', ...
    'IndexOptions','Index vector (dialog)','Indices','[1 4 2 5 3 6]', ...
    'Position',[720 95 770 125]);
B('built-in/Outport','G','Position',[800 103 830 117]);
L = @(a,b) add_line(m,a,b,'autorouting','on');
L('vabc/1','Update Delay/1'); L('Update Delay/1','Vmax/1');
L('Update Delay/1','Vmin/1'); L('Vmax/1','Vsum/1'); L('Vmin/1','Vsum/2');
L('Vsum/1','Zero Sequence/1'); L('Update Delay/1','Add Zero Sequence/1');
L('Zero Sequence/1','Add Zero Sequence/2'); L('Add Zero Sequence/1','Normalize/1');
L('Normalize/1','Limit/1'); L('Limit/1','Error/1');
L('Clock/1','Carrier Angle/1'); L('Carrier Angle/1','Cos/1'); L('Cos/1','Asin/1');
L('Asin/1','Carrier/1'); L('Carrier/1','Error/2');
L('Error/1','Upper On/1'); L('Error/1','Lower On/1');
L('Upper On/1','Upper Double/1'); L('Lower On/1','Lower Double/1');
L('Upper Double/1','Gate Mux/1'); L('Lower Double/1','Gate Mux/2');
L('Gate Mux/1','Gate Order/1'); L('Gate Order/1','G/1');
add_line(ctrl,'dq->abc/1','SVPWM/1','autorouting','on');
add_line(ctrl,'SVPWM/1','Enable Output/1','autorouting','on');
add_block('simulink/Sinks/To Workspace',[ctrl '/Log Vabc Ref'], ...
    'VariableName','ctrl_vabc_ref','SaveFormat','Timeseries', ...
    'Position',[560 60 640 90]);
add_line(ctrl,'dq->abc/1','Log Vabc Ref/1','autorouting','on');
end

function buildSwitchingLoss(inv,junctionPort,tags)
% Averaged switching-loss heat per device:
%   P = fsw*(Vdc/Voff)*[hard*en_own*(Eon+Eoff)(Tj,|i|) + soft*en_opp*Erec(Tj,|i|)]
% hard = the device commutates the phase current (upper: i > 0, lower:
% i < 0); the body diode of a device recovers when the opposite device,
% if its gate is enabled, turns on. Device order: [Au Al Bu Bl Cu Cl].
A = @(lib,name,varargin) add_block(lib,[inv '/' name],varargin{:});
L = @(a,b) add_line(inv,a,b,'autorouting','on');
x = 2000; y = 80;
P = @(col,row) [x+110*col y+60*row x+110*col+70 y+60*row+30];
A('simulink/Signal Routing/From','SL From iabc','GotoTag','iabc_meas','Position',P(0,0));
A('simulink/Signal Routing/Selector','SL Phase To Device','InputPortWidth','3', ...
    'IndexOptions','Index vector (dialog)','Indices','[1 1 2 2 3 3]','Position',P(1,0));
A('simulink/Math Operations/Abs','SL Abs','Position',P(2,0));
A('simulink/Math Operations/Gain','SL Polarity','Gain','[1 -1 1 -1 1 -1]', ...
    'Multiplication','Element-wise(K.*u)','Position',P(2,1));
A('simulink/Logic and Bit Operations/Compare To Zero','SL Hard','relop','>', ...
    'Position',P(3,1));
A('simulink/Signal Attributes/Data Type Conversion','SL Hard Double', ...
    'OutDataTypeStr','double','Position',P(4,1));
A('simulink/Sources/Constant','SL One','Value','1','Position',P(4,2));
A('simulink/Math Operations/Sum','SL Soft','Inputs','+-','Position',P(5,2));
A('simulink/Signal Routing/Mux','SL Tj Mux','Inputs','6','Position',[x y+240 x+5 y+420]);
A('simulink/Discrete/Zero-Order Hold','SL Tj Hold','SampleTime','Tsc','Position',P(1,5));
A('simulink/Math Operations/Bias','SL Tj K','Bias','273.15','Position',P(2,5));
A('simulink/Lookup Tables/2-D Lookup Table','SL Esw', ...
    'Table','sic_Eon_tbl+sic_Eoff_tbl','BreakpointsForDimension1','sic_Tj_tbl', ...
    'BreakpointsForDimension2','sic_I_tbl','InterpMethod','Linear point-slope', ...
    'ExtrapMethod','Clip','Position',P(3,4));
A('simulink/Lookup Tables/2-D Lookup Table','SL Erec', ...
    'Table','sic_Erec_tbl','BreakpointsForDimension1','sic_Tj_tbl', ...
    'BreakpointsForDimension2','sic_I_tbl','InterpMethod','Linear point-slope', ...
    'ExtrapMethod','Clip','Position',P(3,6));
A('simulink/Signal Attributes/Data Type Conversion','SL Not Tripped', ...
    'OutDataTypeStr','double','Position',P(0,8));
A('simulink/Math Operations/Product','SL Enable','Inputs','2','Position',P(1,8));
A('simulink/Signal Routing/Selector','SL Enable Opposite','InputPortWidth','6', ...
    'IndexOptions','Index vector (dialog)','Indices','[2 1 4 3 6 5]','Position',P(2,9));
A('simulink/Math Operations/Product','SL Hard Loss','Inputs','3','Position',P(6,3));
A('simulink/Math Operations/Product','SL Recovery Loss','Inputs','3','Position',P(6,6));
A('simulink/Math Operations/Sum','SL Energy','Inputs','++','Position',P(7,4));
A('simulink/Math Operations/Gain','SL Power','Gain','fsw*ctrl_vdc/sic_Voff', ...
    'Position',P(8,4));
A('simulink/Discrete/Unit Delay','SL Delay','SampleTime','Tsc', ...
    'InitialCondition','0','Position',P(9,4));   % breaks the algebraic loop
A('simulink/Sinks/To Workspace','SL Log','VariableName','sw_loss_W', ...
    'SaveFormat','Timeseries','Position',P(9,3));
A('simulink/Signal Routing/Demux','SL Demux','Outputs','6', ...
    'Position',[x+1100 y+240 x+1105 y+600]);
A('fl_lib/Thermal/Thermal Elements/Thermal Reference','SL Thermal Reference', ...
    'Position',[x+1400 y+700 x+1430 y+730]);
L('SL From iabc/1','SL Phase To Device/1'); L('SL Phase To Device/1','SL Abs/1');
L('SL Phase To Device/1','SL Polarity/1'); L('SL Polarity/1','SL Hard/1');
L('SL Hard/1','SL Hard Double/1'); L('SL One/1','SL Soft/1');
L('SL Hard Double/1','SL Soft/2');
for d = 1:6, L(['Tj degC ' tags{d} '/1'],['SL Tj Mux/' num2str(d)]); end
L('SL Tj Mux/1','SL Tj Hold/1'); L('SL Tj Hold/1','SL Tj K/1');
L('SL Tj K/1','SL Esw/1'); L('SL Abs/1','SL Esw/2');
L('SL Tj K/1','SL Erec/1'); L('SL Abs/1','SL Erec/2');
L('Gate Safe NOT/1','SL Not Tripped/1');
L('Fault Mask Invert/1','SL Enable/1'); L('SL Not Tripped/1','SL Enable/2');
L('SL Enable/1','SL Enable Opposite/1');
L('SL Hard Double/1','SL Hard Loss/1'); L('SL Enable/1','SL Hard Loss/2');
L('SL Esw/1','SL Hard Loss/3');
L('SL Soft/1','SL Recovery Loss/1'); L('SL Enable Opposite/1','SL Recovery Loss/2');
L('SL Erec/1','SL Recovery Loss/3');
L('SL Hard Loss/1','SL Energy/1'); L('SL Recovery Loss/1','SL Energy/2');
L('SL Energy/1','SL Power/1'); L('SL Power/1','SL Delay/1');
L('SL Delay/1','SL Log/1'); L('SL Delay/1','SL Demux/1');
refPort = physicalPorts([inv '/SL Thermal Reference']);
for d = 1:6
    c = ['SL PS ' tags{d}]; h = ['SL Heat ' tags{d}];
    A('nesl_utility/Simulink-PS Converter',c,'Unit','W', ...
        'FilteringAndDerivatives','filter','SimscapeFilterOrder','1', ...
        'InputFilterTimeConstant','1e-4', ...
        'Position',[x+1180 y+240+60*(d-1) x+1220 y+270+60*(d-1)]);
    A('fl_lib/Thermal/Thermal Sources/Controlled Heat Flow Rate Source',h, ...
        'Position',[x+1280 y+235+60*(d-1) x+1310 y+275+60*(d-1)]);
    L(['SL Demux/' num2str(d)],[c '/1']);
    cp = get_param([inv '/' c],'PortHandles'); hp = get_param([inv '/' h],'PortHandles');
    add_line(inv,cp.RConn(1),hp.RConn(1),'autorouting','on');      % S
    % heat flows from port A (RConn2) to port B (LConn1)
    add_line(inv,hp.RConn(2),refPort(1),'autorouting','on');
    add_line(inv,hp.LConn(1),junctionPort(d),'autorouting','on');
end
end

function bypassBlock(block)
pc = get_param(block,'PortConnectivity');
parent = get_param(block,'Parent');
source = pc(1).SrcBlock; sourcePort = pc(1).SrcPort;
destination = pc(2).DstBlock; destinationPort = pc(2).DstPort;
unhook(block); delete_block(block);
sp = get_param(source,'PortHandles');
for k = 1:numel(destination)
    dp = get_param(destination(k),'PortHandles');
    add_line(parent,sp.Outport(sourcePort+1),dp.Inport(destinationPort(k)+1), ...
        'autorouting','on');
end
end

function setIfPresent(block,name,value)
if isfield(get_param(block,'DialogParameters'),name)
    set_param(block,name,value);
end
end

function unhook(block)
lh = get_param(block,'LineHandles');
fields = fieldnames(lh);
for f = 1:numel(fields)
    handles = lh.(fields{f});
    for h = handles(:)'
        if h ~= -1 && ishandle(h)
            try, delete_line(h); catch, end
        end
    end
end
end

function ports = physicalPorts(block)
handles = get_param(block,'PortHandles');
ports = [handles.LConn(:); handles.RConn(:)];
end

function removeDanglingLines(systemPath)
lines = find_system(systemPath,'FindAll','on','SearchDepth',1,'Type','line');
for lineHandle = lines(:).'
    if ~ishandle(lineHandle), continue; end
    try
        source = get_param(lineHandle,'SrcPortHandle');
        destinations = get_param(lineHandle,'DstPortHandle');
    catch
        continue;
    end
    if source == -1 || isempty(destinations) || any(destinations == -1)
        try, delete_line(lineHandle); catch, end
    end
end
end
