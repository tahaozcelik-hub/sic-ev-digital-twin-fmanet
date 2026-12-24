function hist = v3_thermal_history_dt(op,th_C,segStart,segTorque,tEnd,dt,outEvery)
%V3_THERMAL_HISTORY_DT Copy of v3_thermal_history with a selectable step (dt)
% and record decimation (outEvery); used by the validation scripts only, so
% that the generation function stays untouched while data are generated.
% Reduced-order electrothermal trajectory before a simulation.
% The load history is a piecewise-constant torque profile at constant speed.
% Device losses follow the averaged loss model (v3_losses) at the momentary
% junction temperatures; heat flows through the same Cauer ladders as in the
% Simscape model. The coolant warms up along the serial path A -> B -> C by
% the heat it has taken from the upstream legs.
%   op        operating point (op.torque is replaced by the profile)
%   th_C      1x4 thermal capacitances (J/K)
%   segStart  segment start times (s), ascending, segStart(1) = history start
%   segTorque torque of each segment (N*m)
%   tEnd      end of the history (s), default 0
% State order: device-major, [Tj n2 n3 n4] for Au Al Bu Bl Cu Cl.
if nargin < 5 || isempty(tEnd), tEnd = 0; end
if nargin < 6, dt = 0.01; end           % default: 10-ms steps
if nargin < 7, outEvery = 5; end        % default: 20-Hz record
R = op.th_R; W = op.fluid_W_per_K;
% linear network: dx/dt = A x + B P + e Tin
n = 24; A = zeros(n); B = zeros(n,6); e = zeros(n,1);
G = zeros(6,n); g0 = ones(6,1);          % local fluid temperature Tf = G x + g0 Tin
legOf = [1 1 2 2 3 3];
qx = zeros(6,n); q0 = zeros(6,1);        % heat into the fluid q = qx x + q0 Tin
for dev = 1:6
    up = find(legOf < legOf(dev));
    G(dev,:) = sum(qx(up,:),1)/W; g0(dev) = 1 + sum(q0(up))/W;
    s = (dev-1)*4;
    qx(dev,:) = -G(dev,:)/R(dev,4); qx(dev,s+4) = qx(dev,s+4) + 1/R(dev,4);
    q0(dev) = -g0(dev)/R(dev,4);
end
for dev = 1:6
    s = (dev-1)*4;
    for k = 1:3                           % R_k between node k and k+1
        A(s+k,s+k)     = A(s+k,s+k)     - 1/(R(dev,k)*th_C(k));
        A(s+k,s+k+1)   = A(s+k,s+k+1)   + 1/(R(dev,k)*th_C(k));
        A(s+k+1,s+k+1) = A(s+k+1,s+k+1) - 1/(R(dev,k)*th_C(k+1));
        A(s+k+1,s+k)   = A(s+k+1,s+k)   + 1/(R(dev,k)*th_C(k+1));
    end
    A(s+4,:) = A(s+4,:) - qx(dev,:)/th_C(4);
    e(s+4) = -q0(dev)/th_C(4);
    B(s+1,dev) = 1/th_C(1);
end
M = expm([A B e; zeros(7,n+7)]*dt);
Phi = M(1:n,1:n); Gam = M(1:n,n+1:n+6); gam = M(1:n,n+7);
Tin = op.coolant_K;
% start in equilibrium of the first segment
op.torque = segTorque(1);
ss = v3_steady_state(op);
x = reshape(ss.T0',n,1);
tGrid = segStart(1):dt:tEnd+1e-9; nSteps = numel(tGrid)-1;
keep = 1:outEvery:nSteps+1;
hist.t = tGrid(keep)'; nk = numel(keep);
hist.x = zeros(nk,n,'single'); hist.P = zeros(nk,6,'single');
hist.Tf = zeros(nk,3,'single'); hist.torque = zeros(nk,1,'single');
hist.iq = zeros(nk,1,'single');
seg = 1; el = []; row = 0;
for k = 1:nSteps+1
    while seg < numel(segStart) && tGrid(k) >= segStart(seg+1)-1e-9
        seg = seg+1; op.torque = segTorque(seg); el = [];
    end
    [P,~,el] = v3_losses(op,x(1:4:end),el);
    if mod(k-1,outEvery) == 0
        row = row+1; Tf = G*x + g0*Tin;
        hist.x(row,:) = x; hist.P(row,:) = P; hist.Tf(row,:) = Tf([1 3 5]);
        hist.torque(row) = op.torque; hist.iq(row) = el.iq;
    end
    if k <= nSteps, x = Phi*x + Gam*P + gam*Tin; end
end
% end state (last grid point) and matching losses
[P,parts,el] = v3_losses(op,x(1:4:end),el);
hist.T0 = reshape(x,4,6)'; hist.Tfluid = (G*x + g0*Tin)';
hist.end = struct('iq',el.iq,'vd',el.vd,'vq',el.vq,'we',el.we,'P',P, ...
    'Pcond',parts.Pcond,'Psw',parts.Psw,'Pdiode',parts.Pdiode, ...
    'Tfluid',hist.Tfluid,'T0',hist.T0,'spd_int0',el.spd_int0);
end
