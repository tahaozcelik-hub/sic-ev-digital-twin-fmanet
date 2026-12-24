function [Rc,Cc] = v3_foster2cauer(r,tau)
%V3_FOSTER2CAUER Convert a Foster thermal network to the equivalent Cauer
% ladder (continued-fraction expansion of the driving-point impedance).
%   Z(s) = sum r_i/(1+s*tau_i);  ladder: C1 at the junction, then R1, C2, ...
n = numel(r);
D = 1; for k = 1:n, D = conv(D,[tau(k) 1]); end        % descending powers
N = zeros(1,n);
for k = 1:n
    p = r(k);
    for j = [1:k-1 k+1:n], p = conv(p,[tau(j) 1]); end
    N = N + p;
end
Rc = zeros(1,n); Cc = zeros(1,n);
for k = 1:n
    Cc(k) = D(1)/N(1);                 % shunt capacitance: Y = D/N ~ s*C
    D = D - Cc(k)*[N 0];
    D = D(2:end);
    Rc(k) = N(1)/D(1);                 % series resistance: Z = N/D
    if numel(N) > 1
        N = N - Rc(k)*D;
        N = N(2:end);
    end
end
end
