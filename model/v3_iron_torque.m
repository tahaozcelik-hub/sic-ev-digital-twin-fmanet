function t = v3_iron_torque(rpm,ipk)
%V3_IRON_TORQUE Iron-loss torque of the harness PMSM (N*m).
% Open-circuit loss 500 W (hysteresis) + 1500 W (eddy) at 140 Hz, plus the
% current-dependent part 200 W + 600 W at 140 Hz and 350 A.
if nargin < 2, ipk = 0; end
f = abs(rpm)*6/60/140;
p = (500*f+1500*f.^2) + (ipk/350).^2.*(200*f+600*f.^2);
t = p./max(abs(rpm)*2*pi/60,eps);
end
