function weight = datafusionfunction_distance2weight(distance_x)
% DATAFUSIONFUNCTION_DISTANCE2WEIGHT Spatial weight from pixel distance.
%
% Uses a Gaussian PSF model where weight decreases with distance from
% the reference pixel centre.
%
% INPUT:  distance_x - Distance in pixel units
% OUTPUT: weight     - Spatial weight (0 to 1)

sigma_along = 0.6;
psf_any = exp(-distance_x.^2 / (2 * sigma_along^2));
weight = abs(psf_any);
end
