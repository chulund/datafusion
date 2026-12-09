function w_spectral = datafusionfunction_spectral2weight(lambda1, sigma)
% DATAFUSIONFUNCTION_SPECTRAL2WEIGHT Spectral weight from wavelength proximity.
%
% Computes a Gaussian weight based on the difference between a sensor's
% MIR band centre and the Himawari-9 AHI Band 7 reference (3.8289 um).
%
% INPUT:
%   lambda1 - Central wavelength of the sensor band (micrometres)
%   sigma   - Gaussian bandwidth (default: 0.1 um)
%
% OUTPUT:
%   w_spectral - Spectral weight (0 to 1)

lambda2 = 3.8289;  % Himawari-9 AHI Band 7 reference

if nargin < 2 || isempty(sigma)
    sigma = 0.1;
end

w_spectral = exp(-((lambda1 - lambda2).^2) / (2 * sigma^2));
end
