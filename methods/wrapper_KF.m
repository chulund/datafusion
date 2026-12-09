function [bg, dg] = wrapper_KF(FT, p, tuneCaps)
%% wrapper_KF - Wrapper for Table-based Kalman Filter
%
% Runs the KF on a FusionTable with the settings in p.
%
% Input:
%   FT       - FusionTable struct from create_fusion_table
%   p        - Parameter struct with tuning variables
%   tuneCaps - Whether to use weight caps from p
%
% Output:
%   bg       - Background temperature estimate (Nx1)

% Build weight caps
if tuneCaps
    caps = [p.w_him, p.w_gk2a, p.w_s7];
else
    caps = [];
end

% Build parameter struct for table-based KF
pars.variance_base = p.variance_base;
pars.Qww = p.Qww;
pars.H_sys = p.H_sys;
pars.kFire = p.kFire;
pars.deltaT_day = p.deltaT_day;
pars.deltaT_night = p.deltaT_night;
pars.epsConsensus = p.epsConsensus;
pars.trimPerc = p.trimPerc;
pars.weightCaps = caps;
if isfield(p, 'trueUncapped')
    pars.trueUncapped = p.trueUncapped;
end
pars = copy_revision_options(p, pars);
FT = apply_fire_mask_option(FT, p);

% Call optimized table-based Kalman Filter
if nargout > 1
    [bg, dg] = datafusion_KF_STS_table(FT, pars, false);
else
    bg = datafusion_KF_STS_table(FT, pars, false);
end
end
