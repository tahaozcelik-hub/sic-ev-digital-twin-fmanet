function res = v3_validate_thermal(caseIdx,tStop)
%V3_VALIDATE_THERMAL Transient check of the reduced-order thermal model.
% The drive is in thermal equilibrium at torque A (reduced-order model). At
% t = 0 the load steps to torque B and the switched Simscape model is
% simulated for tStop seconds. The reduced-order model is continued over the
% same interval with 1-ms steps. Junction and case-side temperatures of the
% two models are compared after removing the fundamental-frequency ripple
% of the switched model (moving average over one electrical period).
%   res = v3_validate_thermal(k)        one of the predefined cases
%   res = v3_validate_thermal(k,0.4)    simulated time in seconds
% Results are stored in results/validation/thermal_step_XX.mat.
if nargin < 2, tStop = 0.4; end
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'model'),fullfile(root,'src'));
%        rpm   tqA   tqB  flow  coolC  rds_scale
cases = {1500   40   160  10    60     [1 1 1]
         2500  150    30  10    60     [1 1 1]
         1000   60   170   2    60     [1 1 1]
         2000   30   150  10    60     [1.4 1 1]
         2800 -100   120  10    50     [1 1 1]
         1200  100   100  10    65     [1 1 1]};
cs = cases(caseIdx,:);
scn = struct('rpm',cs{1},'torque',cs{2},'flow_lpm',cs{4},'coolant_K',cs{5}+273.15, ...
    'rds_scale',cs{6},'t_stop',tStop,'hist_t',-30,'hist_tq',cs{2});
model = 'SiC_EV_ET_v3';
if ~bdIsLoaded(model), load_system(model); end
timer = tic;
[in,ss,info] = v3_make_input(scn);
op = info.op; op.torque = cs{3};
[~,~,el] = v3_losses(op,ss.T0(:,1),[]);
in = in.setVariable('torque0',cs{3});
in = in.setVariable('spd_int0',el.spd_int0);
in = in.setModelParameter('SimscapeLogDecimation',10);
out = sim(in);
if ~isempty(out.ErrorMessage), error('v3:sim','%s',out.ErrorMessage); end
lg = out.get('simlog_v3'); inv = lg.child('Three_Phase_Inverter');
tms = (0:1e-3:tStop+1e-9)'; legs = 'ABC'; sfx = 'ul';
sim_ = struct('Tj',zeros(numel(tms),6),'Tn3',zeros(numel(tms),6));
T1 = 60/(abs(scn.rpm)*6); nAvg = max(1,round(T1/1e-3));
for d = 1:6
    L = legs(ceil(d/2)); u = 2-mod(d,2); tag = [L sfx(u)];
    S = inv.child(['SiC_Half_Bridge_' L]).child(sprintf('S%d',u));
    sj = S.child('mosfet_junction_temperature').series; [t,iu] = unique(sj.time);
    tj = values(sj,'K'); tj = tj(iu);
    fine = (0:T1/40:tStop)';                    % resolve the ripple before averaging
    tjf = movmean(interp1(t,tj,fine,'linear','extrap'),40);
    sim_.Tj(:,d) = interp1(fine,tjf,tms,'linear','extrap');
    s3 = inv.child(['Cth3_' tag]).child('T').series; [t3,i3] = unique(s3.time);
    v3 = values(s3,'K'); sim_.Tn3(:,d) = interp1(t3,v3(i3),tms,'linear','extrap');
end
% reduced-order model: equilibrium at A, step to B at t = 0, 1-ms steps
op.torque = cs{2};
[~,C] = v3_thermal_network(scn.flow_lpm);
hist = v3_thermal_history_dt(op,C,[-30 0],[cs{2} cs{3}],tStop,1e-3,1);
k = hist.t >= -1e-9;
rom.Tj = double(hist.x(k,1:4:end)); rom.Tn3 = double(hist.x(k,3:4:end));
% the moving average delays the switched-model trace by half a period: apply
% the same averaging to the reduced-order trace before comparing
romJ = movmean(rom.Tj,nAvg,1);
use = tms >= T1;                                % skip the first period (start-up of the averaging)
e = sim_.Tj(use,:)-romJ(use,:); e3 = sim_.Tn3(use,:)-rom.Tn3(use,:);
swing = max(rom.Tj(:))-min(rom.Tj(:));
res = struct('case',caseIdx,'scn',scn,'torqueB',cs{3},'t',tms,'sim',sim_,'rom',rom, ...
    'rmse_Tj',sqrt(mean(e(:).^2)),'max_Tj',max(abs(e(:))),'rmse_Tn3',sqrt(mean(e3(:).^2)), ...
    'max_Tn3',max(abs(e3(:))),'swing_Tj',swing,'wall_s',toc(timer));
outDir = fullfile(root,'results','validation'); if ~exist(outDir,'dir'), mkdir(outDir); end
save(fullfile(outDir,sprintf('thermal_step_%02d.mat',caseIdx)),'-struct','res','-v7');
fprintf('case %d: Tj swing %.2f K, rmse %.3f K, max %.3f K; node-3 rmse %.3f K (%.0f s)\n', ...
    caseIdx,swing,res.rmse_Tj,res.max_Tj,res.rmse_Tn3,res.wall_s);
end
