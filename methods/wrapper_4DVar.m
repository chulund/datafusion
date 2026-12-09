function [bg, dg] = wrapper_4DVar(FT, p, tuneCaps)
%% wrapper_4DVar - Wrapper for Table-based 4DVar
%
% Runs the 4DVar on a FusionTable with the settings in p.
%
% Input:
%   FT       - FusionTable struct from create_fusion_table
%   p        - Parameter struct with tuning variables
%   tuneCaps - Whether to use weight caps from p

% Build weight caps
if tuneCaps
    caps = [p.w_him, p.w_gk2a, p.w_s7];
else
    caps = [];
end

% Build parameter struct for table-based 4DVar
pars.variance_base = p.variance_base;
pars.Q_base = p.Q_base;
pars.maxIters = 100;
pars.stepSize = p.stepSize;
pars.kFire = p.kFire;
pars.deltaT_day = p.deltaT_day;
pars.deltaT_night = p.deltaT_night;
pars.epsConsensus = p.epsConsensus;
pars.trimPerc = p.trimPerc;
pars.weightCaps = caps;
pars = copy_revision_options(p, pars);
FT = apply_fire_mask_option(FT, p);

% Call optimized table-based 4DVar
if nargout > 1
    [bg, dg] = datafusion_4DVar_STS_table(FT, p.Nw, pars, false);
else
    bg = datafusion_4DVar_STS_table(FT, p.Nw, pars, false);
end
end
