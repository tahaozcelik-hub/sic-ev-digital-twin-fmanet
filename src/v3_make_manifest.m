function M = v3_make_manifest()
%V3_MAKE_MANIFEST Frozen scenario list of the v3 benchmark.
% Every row fully specifies one simulation; nothing is resampled at run time.
% Sets: pilot, dev, blind, healthy_extra, severity, transfer_fsw,
% transfer_deadtime, transfer_device, transfer_range, transfer_ctrl,
% transfer_machine, compound. New sets are appended at the end so that the
% identifiers of existing scenarios never change.
here = fileparts(mfilename('fullpath'));
addpath(fullfile(fileparts(here),'model'));
rows = {};
rows = [rows; balanced('pilot',   10,  7001, struct())];
rows = [rows; balanced('dev',     250, 20261218, struct())];
rows = [rows; balanced('blind',   100, 314159, struct())];
rows = [rows; oneClass('healthy_extra','healthy',500, 271828, struct())];
rows = [rows; severitySet(1618033)];
rows = [rows; balanced('transfer_fsw',      30, 1414213, struct('fsw',[10e3 20e3]))];
rows = [rows; balanced('transfer_deadtime', 20, 1732050, struct('dead_time',[0.5e-6 2e-6]))];
rows = [rows; balanced('transfer_device',   30, 2236067, struct('device',true))];
rows = [rows; balanced('transfer_range',    30, 2645751, struct('range',true))];
rows = [rows; compoundSet(3316624)];
rows = [rows; balanced('transfer_ctrl',     20, 3605551, struct('ctrl_bw_hz',[500 2000]))];
rows = [rows; balanced('transfer_machine',  20, 4123105, struct('machine',true))];
M = struct2table(vertcat(rows{:}));
M.id = (1:height(M))';
M = movevars(M,'id','Before',1);
outFolder = fullfile(fileparts(here),'data');
if ~isfolder(outFolder), mkdir(outFolder); end
save(fullfile(outFolder,'manifest_v3.mat'),'M');
T = M; T.rds_base = []; T.rds_aging = []; T.rds_scale = [];
T.hist_t = []; T.hist_tq = [];
T.hist_segments = sum(~isnan(M.hist_t),2);
T.hist_dwell_s = -max(M.hist_t,[],2,'omitnan');
T.rds_scale_A = M.rds_scale(:,1); T.rds_scale_B = M.rds_scale(:,2); T.rds_scale_C = M.rds_scale(:,3);
T.rds_base_A = M.rds_base(:,1); T.rds_base_B = M.rds_base(:,2); T.rds_base_C = M.rds_base(:,3);
writetable(T,fullfile(outFolder,'manifest_v3.csv'));
fprintf('manifest: %d scenarios\n',height(M));
disp(groupsummary(M,{'set','label'}));
end

function rows = balanced(setName,nPerClass,seed,opt)
labels = {'healthy','gate_open','rds_aging','cooling_degradation'};
rows = {};
for k = 1:4
    rows = [rows; oneClass(setName,labels{k},nPerClass,seed+k,opt)]; %#ok<AGROW>
end
end

function rows = oneClass(setName,label,n,seed,opt)
rs = RandStream('mt19937ar','Seed',seed);
rows = cell(n,1);
for q = 1:n
    s = nuisance(rs,opt);
    s.set = string(setName); s.label = string(label);
    switch label
        case 'gate_open'
            s.gate_switch = rs.randi(6);
            s.gate_onset = 0.006 + 0.008*rs.rand;
            if rs.rand < 0.2
                s.fault_period = 0.5e-3 + 2.5e-3*rs.rand;
                s.fault_duty = 0.4 + 0.5*rs.rand;
            end
            s.severity = s.fault_duty;
        case 'rds_aging'
            delta = 0.05 + 0.45*rs.rand;
            s = applyAging(s,delta,rs);
        case 'cooling_degradation'
            s.flow_lpm = exp(log(0.8) + (log(5)-log(0.8))*rs.rand);
            s.severity = s.flow_lpm;
    end
    s.seed = seed; s.rds_scale = s.rds_base.*s.rds_aging;
    rows{q} = s;
end
end

function s = applyAging(s,delta,rs)
u = rs.rand;
if u < 0.60, legs = rs.randi(3);
elseif u < 0.75, legs = setdiff(1:3,rs.randi(3));
else, legs = 1:3;
end
s.rds_aging(legs) = 1 + delta;
s.severity = delta;
end

function rows = severitySet(seed)
rs = RandStream('mt19937ar','Seed',seed);
rows = {};
for delta = [0.02 0.05 0.10 0.15 0.20 0.30 0.40 0.50]
    for q = 1:15
        s = nuisance(rs,struct()); s.set = "severity"; s.label = "rds_aging";
        s = applyAging(s,delta,rs); s.seed = seed; s.rds_scale = s.rds_base.*s.rds_aging;
        rows{end+1,1} = s; %#ok<AGROW>
    end
end
for flow = [7 5.5 4 3 2 1.5 1 0.7]
    for q = 1:15
        s = nuisance(rs,struct()); s.set = "severity"; s.label = "cooling_degradation";
        s.flow_lpm = flow; s.severity = flow; s.seed = seed; s.rds_scale = s.rds_base.*s.rds_aging;
        rows{end+1,1} = s; %#ok<AGROW>
    end
end
for duty = [0.1 0.2 0.35 0.5 0.7 0.9 1 1]
    for q = 1:15
        s = nuisance(rs,struct()); s.set = "severity"; s.label = "gate_open";
        s.gate_switch = rs.randi(6); s.gate_onset = 0.006 + 0.008*rs.rand;
        if duty < 1, s.fault_period = 0.5e-3 + 2.5e-3*rs.rand; end
        s.fault_duty = duty; s.severity = duty; s.seed = seed;
        s.rds_scale = s.rds_base.*s.rds_aging;
        rows{end+1,1} = s; %#ok<AGROW>
    end
end
end

function rows = compoundSet(seed)
% Conditions outside the single-fault label space (not used for training).
rs = RandStream('mt19937ar','Seed',seed);
rows = {};
for q = 1:40      % aged module with degraded cooling
    s = nuisance(rs,struct()); s.set = "compound"; s.label = "aging+cooling";
    s = applyAging(s,0.10+0.40*rs.rand,rs);
    s.flow_lpm = exp(log(0.8) + (log(5)-log(0.8))*rs.rand);
    s.seed = seed; s.rds_scale = s.rds_base.*s.rds_aging; rows{end+1,1} = s; %#ok<AGROW>
end
for q = 1:40      % gate-open fault under degraded cooling
    s = nuisance(rs,struct()); s.set = "compound"; s.label = "gate+cooling";
    s.gate_switch = rs.randi(6); s.gate_onset = 0.006 + 0.008*rs.rand;
    s.flow_lpm = exp(log(0.8) + (log(5)-log(0.8))*rs.rand); s.severity = s.flow_lpm;
    s.seed = seed; s.rds_scale = s.rds_base.*s.rds_aging; rows{end+1,1} = s; %#ok<AGROW>
end
end

function s = nuisance(rs,opt)
% Operating point and unit-to-unit variation common to all classes.
ok = false;
while ~ok
    if isfield(opt,'range')          % outside the development envelope
        if rs.rand < 0.5
            rpm = 3000 + 600*rs.rand; coolant = 58 + 6*rs.randn;
        else
            rpm = 800 + 2200*rs.rand; coolant = 25 + 15*rs.rand;
        end
        torqueMax = 150;
    else
        rpm = 800 + 2200*rs.rand; coolant = 58 + 6*rs.randn; torqueMax = 180;
    end
    pmScale = 1; lScale = 1;
    if isfield(opt,'machine'), pmScale = 0.85 + 0.30*rs.rand; lScale = 0.7 + 0.7*rs.rand; end
    kt = 0.9*pmScale;
    [torque,ok] = drawTorque(rs,rpm,torqueMax,kt);
end
% load history before the simulated window: piecewise-constant torque at
% constant speed over 30 s; one quarter of the scenarios are in equilibrium
histT = nan(1,8); histQ = nan(1,8);
if rs.rand < 0.25
    histT(1) = -30; histQ(1) = torque;
else
    starts = -exp(log(0.3) + (log(20)-log(0.3))*rs.rand); tqs = torque;
    while starts(1) > -30 && numel(starts) < 8
        okPrev = false;
        while ~okPrev, [tqPrev,okPrev] = drawTorque(rs,rpm,torqueMax,kt); end
        starts = [starts(1)-exp(log(0.5) + (log(12)-log(0.5))*rs.rand) starts]; %#ok<AGROW>
        tqs = [tqPrev tqs]; %#ok<AGROW>
    end
    starts(1) = -30;
    histT(1:numel(starts)) = round(starts,2); histQ(1:numel(starts)) = tqs;
end
s.set = ""; s.label = "";
s.rpm = rpm; s.torque = torque; s.hist_t = histT; s.hist_tq = histQ;
s.vdc = 700 + 140*rs.rand;
if ~isfield(opt,'range') || coolant > 40, coolant = min(max(coolant,40),72); end
s.coolant_C = coolant;
s.flow_lpm = min(max(10 + 0.6*rs.randn,8.5),11.5);
s.rds_base = min(max(1 + 0.04*rs.randn(1,3),0.9),1.1);
s.rds_aging = [1 1 1];
s.rds_scale = s.rds_base;
s.dc_R = 0.015 + 0.015*rs.rand;
s.gate_switch = 0; s.gate_onset = 1e9; s.fault_period = 1e-3; s.fault_duty = 1;
s.fsw = 15e3; s.dead_time = 1e-6; s.esw_scale = 1; s.rth_scale = 1;
s.ctrl_bw_hz = 1000; s.pm_scale = pmScale; s.l_scale = lScale;
if isfield(opt,'ctrl_bw_hz'), s.ctrl_bw_hz = opt.ctrl_bw_hz(rs.randi(numel(opt.ctrl_bw_hz))); end
if isfield(opt,'fsw'), s.fsw = opt.fsw(rs.randi(numel(opt.fsw))); end
if isfield(opt,'dead_time'), s.dead_time = opt.dead_time(rs.randi(numel(opt.dead_time))); end
if isfield(opt,'device')            % a different module type
    s.esw_scale = 0.7 + 0.7*rs.rand; s.rth_scale = 0.8 + 0.45*rs.rand;
    s.rds_base = s.rds_base*(0.75 + 0.55*rs.rand); s.rds_scale = s.rds_base;
end
s.t_stop = 0.024; s.severity = 0; s.seed = 0;
end

function [torque,ok] = drawTorque(rs,rpm,torqueMax,kt)
if rs.rand < 0.85, torque = 20 + (torqueMax-20)*rs.rand;
else, torque = -(20 + 130*rs.rand);
end
iq = torque/kt;
for it = 1:10, iq = (torque + v3_iron_torque(rpm,abs(iq)))/kt; end
ok = abs(iq) <= 215;
end
