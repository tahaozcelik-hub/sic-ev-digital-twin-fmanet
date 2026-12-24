function rec = v3_run_scenario(scn)
%V3_RUN_SCENARIO Simulate one scenario and return a compact raw record.
% The record holds noise-free signals; sensor imperfections and features
% are applied later (v3_build_dataset) so that robustness studies reuse
% the same simulations.
%   rec.c   control-rate samples (2*fsw, carrier extrema), single precision
%   rec.h   500-kHz phase currents and dc-link voltage (with switching ripple)
%   rec.th  1-kHz thermal samples of the simulated window
%   rec.slow 20-Hz reduced-order thermal history before the window
%   rec.meta scenario, analytic steady state and consistency checks
model = 'SiC_EV_ET_v3';
if ~bdIsLoaded(model), load_system(model); end
timer = tic;
[in,ss,info] = v3_make_input(scn);
scn = info.scn;
out = sim(in);
if ~isempty(out.ErrorMessage), error('v3:sim','%s',out.ErrorMessage); end
lg = out.get('simlog_v3');
inv = lg.child('Three_Phase_Inverter');
pm = lg.child('FEM_Parameterized_PMSM');
Tsc = 1/(2*scn.fsw);
tk = (0:floor(scn.t_stop/Tsc+1e-9))'*Tsc;
[t,iu] = unique(pm.child('i_a').series.time);
get = @(node,unit) subsref(values(node.series,unit),substruct('()',{iu}));
smp = @(x) single(interp1(t,x,tk,'linear','extrap'));
% mean over each control period (sample k = mean of the period ending at tk(k))
avgp = @(x) single([x(1); diff(interp1(t,cumtrapz(t,x),tk,'linear','extrap'))/Tsc]);

c.t = single(tk);
cs = lg.child('Current_Sensor');
c.iabc = [smp(get(cs.child('i_a'),'A')) smp(get(cs.child('i_b'),'A')) smp(get(cs.child('i_c'),'A'))];
vr = out.get('ctrl_vabc_ref');
c.vref = single(interp1(vr.Time,vr.Data,tk,'previous','extrap'));
c.vabc = [avgp(get(pm.child('v_a'),'V')) avgp(get(pm.child('v_b'),'V')) avgp(get(pm.child('v_c'),'V'))];
c.vdc = smp(get(inv.child('DC_Link_Capacitor').child('v'),'V'));
c.idc = -avgp(get(lg.child('V_Src').child('i'),'A'));     % battery discharge > 0
c.speed = smp(get(pm.child('angular_velocity'),'rad/s'));
c.angle = smp(get(pm.child('angular_position'),'rad'));
c.torque = avgp(get(pm.child('electrical_torque'),'N*m'));
c.idq = [smp(get(pm.child('i_d'),'A')) smp(get(pm.child('i_q'),'A'))];
sw = out.get('sw_loss_W');
c.psw = single(interp1(sw.Time,sw.Data,tk,'previous','extrap'));
legs = 'ABC'; sfx = 'ul';
c.vds = zeros(numel(tk),6,'single'); c.isw = c.vds; c.pcond = c.vds; c.pdiode = c.vds;
tms = (0:1e-3:scn.t_stop+1e-9)';
th.t = single(tms); th.Tj = zeros(numel(tms),6,'single'); th.Tn2 = th.Tj; th.Tn3 = th.Tj; th.Tn4 = th.Tj;
tjMax = -inf;
for d = 1:6
    L = legs(ceil(d/2)); u = 2-mod(d,2); tag = [L sfx(u)];
    hb = inv.child(['SiC_Half_Bridge_' L]);
    S = hb.child(sprintf('S%d',u)); D = hb.child(sprintf('D%d',u));
    c.vds(:,d) = smp(get(S.child('vds'),'V'));
    c.isw(:,d) = smp(get(S.child('i'),'A'));
    c.pcond(:,d) = avgp(get(S.child('power_dissipated'),'W'));
    c.pdiode(:,d) = avgp(get(D.child('power_dissipated'),'W'));
    tj = get(S.child('mosfet_junction_temperature'),'K'); tjMax = max(tjMax,max(tj));
    th.Tj(:,d) = single(interp1(t,tj,tms,'linear','extrap'));
    th.Tn2(:,d) = single(interp1(t,get(inv.child(['Cth2_' tag]).child('T'),'K'),tms,'linear','extrap'));
    th.Tn3(:,d) = single(interp1(t,get(inv.child(['Cth3_' tag]).child('T'),'K'),tms,'linear','extrap'));
    th.Tn4(:,d) = single(interp1(t,get(inv.child(['Cth4_' tag]).child('T'),'K'),tms,'linear','extrap'));
end
h.fs = 500e3; th_ = (0:floor(scn.t_stop*h.fs+1e-9))'/h.fs;
hs = @(x) single(interp1(t,x,th_,'linear','extrap'));
h.iabc = [hs(get(cs.child('i_a'),'A')) hs(get(cs.child('i_b'),'A')) hs(get(cs.child('i_c'),'A'))];
h.vdc = hs(get(inv.child('DC_Link_Capacitor').child('v'),'V'));
trip = out.get('thermal_trip_latched');
meta.scn = scn; meta.ss = ss; meta.rth_jf = info.rth_jf;
meta.fluid_W_per_K = info.fluid_W_per_K; meta.th_R = info.op.th_R;
meta.tj_max_C = tjMax-273.15;
meta.tripped = any(trip.Data(:) > 0);
% consistency of the analytic steady state with the simulated pre-fault losses
% (inverter total between 4 ms and the fault onset; per device only when a
% whole number of electrical periods fits into that span)
tOnset = min([scn.gate_times(:); scn.t_stop]);
T1 = 60/(abs(scn.rpm)*6);
k1 = find(tk <= tOnset-1e-9,1,'last'); k0 = find(tk >= 0.004,1);
pall = double(c.pcond+c.pdiode+c.psw);
meta.loss_ana_W = ss.P';
meta.loss_tot_err_pct = 100*(sum(ss.P)/mean(sum(pall(k0+1:k1,:),2))-1);
nPer = floor((tk(k1)-0.004)/T1);
if nPer >= 1
    kp = find(tk >= tk(k1)-nPer*T1-1e-9,1);
    meta.loss_sim_W = mean(pall(kp+1:k1,:),1);
    meta.loss_err_pct = 100*(ss.P'./meta.loss_sim_W-1);
else
    meta.loss_sim_W = nan(1,6); meta.loss_err_pct = nan(1,6);
end
meta.wall_s = toc(timer);
meta.created = char(datetime('now','Format','yyyy-MM-dd HH:mm:ss'));
rec.c = c; rec.h = h; rec.th = th; rec.slow = info.hist; rec.meta = meta;
end
