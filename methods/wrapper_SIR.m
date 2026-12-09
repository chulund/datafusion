function [bg, dg] = wrapper_SIR(FT, p, tuneCaps, nPart)
%% wrapper_SIR - Wrapper for Table-based SIR Particle Filter
%
% Runs the SIR on a FusionTable with the settings in p.
%
% Input:
%   FT       - FusionTable struct from create_fusion_table
%   p        - Parameter struct with tuning variables
%   tuneCaps - Whether to use weight caps from p
%   nPart    - Number of particles

% Build weight caps
if tuneCaps
    caps = [p.w_him, p.w_gk2a, p.w_s7];
else
    caps = [];
end

% Build parameter struct for table-based SIR
pars.variance_base = p.variance_base;
pars.Q_process = p.Q_process;
pars.kFire = p.kFire;
pars.deltaT_day = p.deltaT_day;
pars.deltaT_night = p.deltaT_night;
pars.epsConsensus = p.epsConsensus;
pars.trimPerc = p.trimPerc;
pars.weightCaps = caps;
pars.N_particles = nPart;
pars = copy_revision_options(p, pars);
FT = apply_fire_mask_option(FT, p);

% Call optimized table-based SIR
if nargout > 1
    [bg, dg] = datafusion_SIR_STS_table(FT, pars, false);
else
    bg = datafusion_SIR_STS_table(FT, pars, false);
end
end
