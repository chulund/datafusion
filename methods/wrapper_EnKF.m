function [bg, dg] = wrapper_EnKF(FT, p, tuneCaps, nEns)
%% wrapper_EnKF - Wrapper for Table-based Ensemble Kalman Filter
%
% Runs the EnKF on a FusionTable with the settings in p.
%
% Input:
%   FT       - FusionTable struct from create_fusion_table
%   p        - Parameter struct with tuning variables
%   tuneCaps - Whether to use weight caps from p
%   nEns     - Ensemble size

% Build weight caps
if tuneCaps
    caps = [p.w_him, p.w_gk2a, p.w_s7];
else
    caps = [];
end

% Build parameter struct for table-based EnKF
pars.variance_base = p.variance_base;
pars.Q_process = p.Q_process;
pars.noiseScale = p.noiseScale;
pars.covInfl = p.covInfl;
pars.kFire = p.kFire;
pars.deltaT_day = p.deltaT_day;
pars.deltaT_night = p.deltaT_night;
pars.epsConsensus = p.epsConsensus;
pars.trimPerc = p.trimPerc;
pars.weightCaps = caps;
pars.N_ens = nEns;
pars = copy_revision_options(p, pars);
FT = apply_fire_mask_option(FT, p);

% Call optimized table-based EnKF
if nargout > 1
    [bg, dg] = datafusion_EnKF_STS_table(FT, pars, false);
else
    bg = datafusion_EnKF_STS_table(FT, pars, false);
end
end
