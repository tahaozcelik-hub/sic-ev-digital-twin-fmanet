function ss = v3_steady_state(op)
%V3_STEADY_STATE Analytic periodic steady state of the healthy drive.
% Averaged device losses (v3_losses) and the node temperatures of the six
% Cauer ladders in thermal equilibrium.
%   op: fields of v3_losses plus op.th_R (6x4), op.coolant_K, op.fluid_W_per_K
T = op.coolant_K*ones(6,1); Tfluid = T; el = [];
for it = 1:60
    [P,parts,el] = v3_losses(op,T,el);
    legP = [P(1)+P(2) P(3)+P(4) P(5)+P(6)];
    upstream = [0 legP(1) legP(1)+legP(2)];
    Tfluid = op.coolant_K + reshape(upstream([1 1 2 2 3 3]),6,1)/op.fluid_W_per_K;
    Tnew = Tfluid + P.*sum(op.th_R,2);
    if max(abs(Tnew-T)) < 1e-7, T = Tnew; break; end
    T = Tnew;
end
ss.iq = el.iq; ss.vd = el.vd; ss.vq = el.vq; ss.we = el.we;
ss.P = P; ss.Pcond = parts.Pcond; ss.Psw = parts.Psw; ss.Pdiode = parts.Pdiode;
ss.Tfluid = Tfluid(:)';
n4 = Tfluid + P.*op.th_R(:,4);
n3 = n4 + P.*op.th_R(:,3);
n2 = n3 + P.*op.th_R(:,2);
ss.T0 = [T n2 n3 n4];
ss.spd_int0 = el.spd_int0;
end
