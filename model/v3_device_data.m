function d = v3_device_data()
%V3_DEVICE_DATA Loss and machine data shared by the model and the analytic
% steady-state initialisation. Source: Infineon FS03MR12A6MA1B datasheet,
% Rev. 1.00 (2021-03-23), and the MathWorks PMSM drive harness.
d.PM = 0.1; d.N = 6; d.Ld = 2e-4; d.Lq = 2e-4; d.L0 = 1.8e-4; d.Rs = 0.013;
% conduction (p. 4 and p. 8, VGS = 15 V); 175 degC extrapolated
d.TjR_tbl = 273.15 + [25 50 75 100 125 150 175];
d.Rds_T   = 1e-3*[2.75 2.92 3.18 3.55 4.00 4.55 5.20];
d.I_tbl   = [0 50 100 200 300 400 500 600 700 800];
d.Rds_I   = 1 + 9.2e-5*(d.I_tbl-400);
d.Von_tbl = (d.Rds_T(:)*d.Rds_I).*d.I_tbl;
% switching energies (p. 9-10: 600 V, RG = 5.1 Ohm, -5/+15 V). Curves exist
% for 125 and 150 degC; the 25 degC row scales the 125 degC curve by the
% tabulated 400-A ratio and the 175 degC row is a linear extrapolation.
d.Voff   = 600;
d.Tj_tbl = 273.15 + [25 125 150 175];
eon125  = [0 3.17 5.49 10.24 14.95 19.52 23.91 28.23 32.67 37.50];
eon150  = [0 3.23 5.62 10.52 15.40 20.17 24.75 29.15 33.40 37.60];
eoff125 = [0 1.01 2.73  7.08 12.26 17.95 24.02 30.42 37.39 45.17];
eoff150 = [0 1.02 2.76  7.22 12.50 18.21 24.19 30.48 37.42 45.44];
erec125 = [0 0.63 1.09  2.10  3.04  3.83  4.51  5.13  5.71  6.28];
erec150 = [0 0.71 1.26  2.43  3.55  4.48  5.25  5.92  6.54  7.15];
d.Eon_tbl  = 1e-3*[eon125*(19.48/19.85);  eon125;  eon150;  2*eon150-eon125];
d.Eoff_tbl = 1e-3*[eoff125*(17.61/17.95); eoff125; eoff150; 2*eoff150-eoff125];
d.Erec_tbl = 1e-3*[erec125*(1.4/4.1);     erec125; erec150; 2*erec150-erec125];
d.Goff = 1e-7;
d.diode_Vf = 2.6;        % 4.4 V at 400 A (datasheet 4.42 V at 25 degC)
d.diode_Ron = 4.5e-3;
end
