function [P,parts,el] = v3_losses(op,T,el)
%V3_LOSSES Averaged device losses of the healthy drive at given junction temperatures.
% Ideal sinusoidal currents and SVPWM duty cycles over one fundamental
% period; conduction, switching (incl. diode recovery) and dead-time diode
% conduction loss of the six switch positions [Au Al Bu Bl Cu Cl].
%   op.rpm, op.torque, op.vdc, op.fsw, op.dead_time, op.rds_scale (1x3);
%   optional op.esw_scale, op.pm_scale, op.l_scale
%   T   6x1 junction temperatures (K)
%   el  electrical quantities from an earlier call with the same op (optional)
if nargin < 3 || isempty(el)
    d = v3_device_data();
    if isfield(op,'esw_scale')
        d.Eon_tbl = op.esw_scale*d.Eon_tbl; d.Eoff_tbl = op.esw_scale*d.Eoff_tbl;
        d.Erec_tbl = op.esw_scale*d.Erec_tbl;
    end
    if isfield(op,'pm_scale'), d.PM = op.pm_scale*d.PM; end
    if isfield(op,'l_scale'), d.Ld = op.l_scale*d.Ld; d.Lq = op.l_scale*d.Lq; end
    el.we = op.rpm*2*pi/60*d.N;
    iq = op.torque/(1.5*d.N*d.PM);       % load torque plus iron-loss torque
    for it = 1:20
        iq = (op.torque + v3_iron_torque(op.rpm,abs(iq)))/(1.5*d.N*d.PM);
    end
    el.iq = iq; el.vd = -el.we*d.Lq*iq; el.vq = d.Rs*iq + el.we*d.PM;
    el.spd_int0 = op.torque + v3_iron_torque(op.rpm,abs(iq));
    psi = linspace(0,2*pi,721); psi(end) = [];
    shift = [0 -2*pi/3 2*pi/3];
    v = zeros(3,numel(psi)); i = v;
    for k = 1:3
        i(k,:) = iq*cos(psi+shift(k));
        v(k,:) = el.vq*cos(psi+shift(k)) + el.vd*sin(psi+shift(k));
    end
    v0 = -0.5*(max(v,[],1)+min(v,[],1));
    duty = min(max(0.5 + (v+v0)/op.vdc,0),1);
    dt = op.dead_time*op.fsw;
    leg = [1 1 2 2 3 3];
    ik = i(leg,:); el.a = abs(ik);
    el.hard = ik > 0; el.hard([2 4 6],:) = ik([2 4 6],:) < 0;
    el.on = max(duty(leg,:)-dt,0);
    el.on([2 4 6],:) = max(1-duty([1 2 3],:)-dt,0);
    el.diode = ~el.hard.*(2*dt).*(d.diode_Vf*el.a + d.diode_Ron*el.a.^2);
    el.scale = reshape(op.rds_scale(leg),6,1);
    el.kv = op.fsw*op.vdc/d.Voff;
    el.Fv = griddedInterpolant({d.TjR_tbl,d.I_tbl},d.Von_tbl,'linear','nearest');
    el.Fe = griddedInterpolant({d.Tj_tbl,d.I_tbl},d.Eon_tbl+d.Eoff_tbl,'linear','nearest');
    el.Fr = griddedInterpolant({d.Tj_tbl,d.I_tbl},d.Erec_tbl,'linear','nearest');
    el.Tlim = [d.TjR_tbl(1) d.TjR_tbl(end)];
end
Tq = repmat(min(max(T(:),el.Tlim(1)),el.Tlim(2)),1,size(el.a,2));
von = el.scale.*el.Fv(Tq,el.a);
parts.Pcond = mean(el.on.*von.*el.a,2);
parts.Psw = el.kv*(mean(el.Fe(Tq,el.a).*el.hard,2) + mean(el.Fr(Tq,el.a).*~el.hard,2));
parts.Pdiode = mean(el.diode,2);
P = parts.Pcond + parts.Psw + parts.Pdiode;
end
