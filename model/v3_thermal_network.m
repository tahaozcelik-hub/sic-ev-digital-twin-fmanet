function [R,C,info] = v3_thermal_network(flow_lpm)
%V3_THERMAL_NETWORK Cauer ladder of one switch position versus coolant flow.
%   [R,C] = v3_thermal_network(Q) returns R = [R1 R2 R3 R4] (K/W) and
%   C = [C1 C2 C3 C4] (J/K) for the ladder
%       junction(C1) -R1- n2(C2) -R2- n3(C3) -R3- n4(C4) -R4- fluid.
%   At Q = 10 dm^3/min the ladder is the exact Cauer equivalent of the
%   datasheet Foster fit (RthJF = 0.1003 K/W). For other flow rates the two
%   coolant-side resistances R3 and R4 are scaled by a common factor so that
%   the steady-state RthJF follows the datasheet RthJF(flow) curve,
%       RthJF(Q) = 0.0700 + 0.0692*Q^-0.359   (fit of 4...14 dm^3/min,
%   rms error 8e-5 K/W). Below 4 dm^3/min this is an extrapolation.
r_foster   = [0.0101 0.0372 0.0360 0.0170];     % K/W
tau_foster = [0.0053 0.0400 0.2723 1.1569];     % s
[R,C] = v3_foster2cauer(r_foster,tau_foster);
rthNominal = sum(R);
rthFlow = @(q) 0.0692*q.^(-0.359);
rth = rthNominal + rthFlow(flow_lpm) - rthFlow(10);
scale = (rth - R(1) - R(2))/(R(3)+R(4));
R(3:4) = scale*R(3:4);
info.rth_jf = sum(R);
info.rth_ratio = sum(R)/rthNominal;
info.coolant_side_scale = scale;
% 50/50 water-glycol at 60 degC: rho*cp/60000 per dm^3/min
info.fluid_W_per_K = 1050*3400/60000*flow_lpm;
end
