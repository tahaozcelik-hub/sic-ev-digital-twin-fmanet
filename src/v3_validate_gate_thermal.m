function res = v3_validate_gate_thermal(caseIdx,tStop)
%V3_VALIDATE_GATE_THERMAL Device temperatures during a sustained gate-open fault.
% The drive is in thermal equilibrium; at t = 20 ms the gate of one switch is
% blocked permanently and the switched model is simulated for tStop seconds.
% The junction temperatures of the six switches (fundamental-frequency ripple
% removed by a moving average over one electrical period) are stored at 1 ms.
% Results: results/validation/gate_thermal_XX.mat
if nargin < 2, tStop = 0.5; end
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'model'),fullfile(root,'src'));
%        rpm   torque  switch (1..6 = Au Al Bu Bl Cu Cl)
cases = {1500  120     1
         2500   60     4};
cs = cases(caseIdx,:); tOn = 0.02;
gt = 1e9*ones(1,6); gt(cs{3}) = tOn;
scn = struct('rpm',cs{1},'torque',cs{2},'gate_times',gt,'t_stop',tStop);
model = 'SiC_EV_ET_v3';
if ~bdIsLoaded(model), load_system(model); end
timer = tic;
in = v3_make_input(scn);
in = in.setModelParameter('SimscapeLogDecimation',10);
out = sim(in);
if ~isempty(out.ErrorMessage), error('v3:sim','%s',out.ErrorMessage); end
lg = out.get('simlog_v3'); inv = lg.child('Three_Phase_Inverter');
tms = (0:1e-3:tStop+1e-9)'; legs = 'ABC'; T1 = 60/(abs(scn.rpm)*6);
Tj = zeros(numel(tms),6); TjMax = zeros(1,6);
for d = 1:6
    L = legs(ceil(d/2)); u = 2-mod(d,2);
    S = inv.child(['SiC_Half_Bridge_' L]).child(sprintf('S%d',u));
    sj = S.child('mosfet_junction_temperature').series; [t,iu] = unique(sj.time);
    tj = values(sj,'K'); tj = tj(iu); TjMax(d) = max(tj);
    fine = (0:T1/40:tStop)';
    Tj(:,d) = interp1(fine,movmean(interp1(t,tj,fine,'linear','extrap'),40),tms,'linear','extrap');
end
k0 = find(tms >= tOn-T1,1); kE = numel(tms)-ceil(T1/1e-3);
res = struct('case',caseIdx,'scn',scn,'t',tms,'Tj',Tj,'TjMax',TjMax,'Tj_before',Tj(k0,:), ...
    'Tj_end',Tj(kE,:),'dTj',Tj(kE,:)-Tj(k0,:),'t_fault',tOn,'wall_s',toc(timer));
outDir = fullfile(root,'results','validation'); if ~exist(outDir,'dir'), mkdir(outDir); end
save(fullfile(outDir,sprintf('gate_thermal_%02d.mat',caseIdx)),'-struct','res','-v7');
fprintf('gate case %d (switch %d): dTj after %.2f s = [%s] K (%.0f s)\n',caseIdx,cs{3}, ...
    tms(kE)-tOn,sprintf('%.2f ',res.dTj),res.wall_s);
end
