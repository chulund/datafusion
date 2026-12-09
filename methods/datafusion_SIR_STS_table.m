function [xPF, dg] = datafusion_SIR_STS_table(FT, pars, verbose)
% datafusion_SIR_STS_table — Table-based SIR Particle Filter with pre-computed STS weights
%
% Works on the fixed-size arrays of a FusionTable (create_fusion_table.m).
%
% Inputs:
%   FT      - FusionTable struct from create_fusion_table
%   pars    - Parameter struct with tunable fields. Optional fields:
%             seed    - RNG seed applied at the start (default: none)
%             qcInnov - 'forecast' gates every observation against the
%                       particle forecast; default applies no innovation test
%   verbose - Boolean for debug output
%
% Outputs:
%   xPF - Estimated state (Nx1)
%   dg  - (optional) per-epoch diagnostics: fcstMean, fcstVar, Rahi, pitAhi,
%         neff (before resampling), resampled

if nargin < 3, verbose = false; end
if isfield(pars, 'seed') && ~isempty(pars.seed), rng(pars.seed, 'twister'); end
gateForecast = isfield(pars, 'qcInnov') && strcmp(pars.qcInnov, 'forecast');
wantDiag = nargout > 1;

%% ========== EXTRACT PARAMETERS ==========
Np = pars.N_particles;
variance_base = pars.variance_base;
processNoiseStd = sqrt(pars.Q_process);
kFire = pars.kFire;
deltaT_day = pars.deltaT_day;
deltaT_night = pars.deltaT_night;
epsConsensus = pars.epsConsensus;
trimPerc = pars.trimPerc;

% Weight caps
if isfield(pars, 'weightCaps') && ~isempty(pars.weightCaps)
    cap_him  = pars.weightCaps(1);
    cap_gk2a = pars.weightCaps(2);
    cap_s7   = pars.weightCaps(3);
else
    cap_him = 0.25; cap_gk2a = 0.25; cap_s7 = 0.50;
end

%% ========== EXTRACT FROM FUSION TABLE ==========
N = FT.N;
DtcMIR = FT.DtcMIR;
T_ratio = FT.T_ratio;
isDay = FT.isDay;

HimMIR = FT.HimMIR;
HimFMA = FT.HimFMA;

Gk2aMIR = FT.Gk2aMIR;
W_raw_gk2a = FT.W_raw_gk2a;

S7MIR = FT.S7MIR;
W_raw_s7 = FT.W_raw_s7;

%% ========== INITIALIZE PARTICLES ==========
% Find first valid value
if ~isnan(HimMIR(1))
    x0 = HimMIR(1);
elseif any(~isnan(Gk2aMIR(1,:)))
    x0 = Gk2aMIR(1, find(~isnan(Gk2aMIR(1,:)), 1));
elseif any(~isnan(S7MIR(1,:)))
    x0 = S7MIR(1, find(~isnan(S7MIR(1,:)), 1));
else
    x0 = 300;
end

s0 = 1;
if isfield(pars, 'P0') && ~isempty(pars.P0), s0 = sqrt(pars.P0); end
particles = x0 + s0 * randn(Np, 1);
weights = (1/Np) * ones(Np, 1);
xPF = zeros(N, 1);
dg = struct();
if wantDiag
    for f = {'fcstMean', 'fcstVar', 'Rahi', 'pitAhi', 'neff'}, dg.(f{1}) = NaN(N, 1); end
    dg.resampled = false(N, 1);
end

%% ========== MAIN LOOP ==========
for k = 1:N
    %% (A) PROPAGATE PARTICLES
    particles = T_ratio(k) * particles + processNoiseStd * randn(Np, 1);
    xf_mean = sum(weights .* particles);
    xf_var  = sum(weights .* (particles - xf_mean).^2);
    if wantDiag, dg.fcstMean(k) = xf_mean; dg.fcstVar(k) = xf_var; end
    innovOK = @(meas, R) ~gateForecast || abs(meas - xf_mean) <= kFire * sqrt(xf_var + R);

    %% (B) BUILD MEASUREMENTS (same pattern as EnKF)
    flagDay = isDay(k);
    dtThr = deltaT_day * flagDay + deltaT_night * (~flagDay);

    meas_him = HimMIR(k);

    gk_mask = ~isnan(Gk2aMIR(k,:));
    use_firemask = (HimFMA(k) == 0);
    if use_firemask && any(gk_mask)
        meas_gk = mean(Gk2aMIR(k, gk_mask), 'omitnan');
        gk_hasdata = true;
    else
        meas_gk = NaN;
        gk_hasdata = false;
    end

    s7_mask = ~isnan(S7MIR(k,:));
    meas_s7 = mean(S7MIR(k, s7_mask), 'omitnan');

    reps = [meas_him, meas_gk, meas_s7];
    medRep = median(reps, 'omitnan');

    him_valid = ~isnan(meas_him) && abs(meas_him - medRep) <= epsConsensus;
    gk_valid  = gk_hasdata && abs(meas_gk - medRep) <= epsConsensus;
    s7_valid  = ~isnan(meas_s7) && abs(meas_s7 - medRep) <= epsConsensus;

    totalCap = cap_him*him_valid + cap_gk2a*gk_valid + cap_s7*s7_valid;

    z_meas = [];
    R_meas = [];

    if totalCap > 0
        share_him  = cap_him * him_valid / totalCap;
        share_gk2a = cap_gk2a * gk_valid / totalCap;
        share_s7   = cap_s7 * s7_valid / totalCap;

        %% --- HIMAWARI ---
        if him_valid
            R_him = variance_base / share_him;
            if wantDiag  % predictive check before the temperature and innovation gates
                dg.Rahi(k) = R_him;
                dg.pitAhi(k) = sum(weights .* 0.5 .* erfc(-(meas_him - particles) ./ sqrt(2 * R_him)));
            end
            if meas_him <= DtcMIR(k) + dtThr && innovOK(meas_him, R_him)
                z_meas(end+1) = meas_him;
                R_meas(end+1) = R_him;
            end
        end

        %% --- GK2A ---
        if gk_valid
            meas_vec = Gk2aMIR(k, gk_mask);
            w_raw_vec = W_raw_gk2a(k, gk_mask);

            n_gk = numel(meas_vec);
            if n_gk > 2
                [sorted_meas, sortIdx] = sort(meas_vec);
                drop = floor(trimPerc * n_gk);
                keepIdx = (1+drop):(n_gk-drop);
                meas_vec = sorted_meas(keepIdx);
                w_raw_vec = w_raw_vec(sortIdx(keepIdx));
            end

            sum_raw = sum(w_raw_vec);
            if sum_raw > 0
                final_weights = (w_raw_vec / sum_raw) * share_gk2a;
            else
                final_weights = repmat(share_gk2a / numel(meas_vec), size(meas_vec));
            end

            for i = 1:numel(meas_vec)
                vv = meas_vec(i);
                fw = final_weights(i);
                if vv <= DtcMIR(k) + dtThr && innovOK(vv, variance_base / fw)
                    z_meas(end+1) = vv;
                    R_meas(end+1) = variance_base / fw;
                end
            end
        end

        %% --- SENTINEL-3 S7 ---
        if s7_valid
            meas_vec = S7MIR(k, s7_mask);
            w_raw_vec = W_raw_s7(k, s7_mask);

            n_s7 = numel(meas_vec);
            if n_s7 > 2
                [sorted_meas, sortIdx] = sort(meas_vec);
                drop = floor(trimPerc * n_s7);
                keepIdx = (1+drop):(n_s7-drop);
                meas_vec = sorted_meas(keepIdx);
                w_raw_vec = w_raw_vec(sortIdx(keepIdx));
            end

            sum_raw = sum(w_raw_vec);
            if sum_raw > 0
                final_weights = (w_raw_vec / sum_raw) * share_s7;
            else
                final_weights = repmat(share_s7 / numel(meas_vec), size(meas_vec));
            end

            for i = 1:numel(meas_vec)
                vv = meas_vec(i);
                fw = final_weights(i);
                if vv <= DtcMIR(k) + dtThr && innovOK(vv, variance_base / fw)
                    z_meas(end+1) = vv;
                    R_meas(end+1) = variance_base / fw;
                end
            end
        end
    end

    %% (C) UPDATE WEIGHTS
    if ~isempty(z_meas)
        for j = 1:numel(z_meas)
            z = z_meas(j);
            R = R_meas(j);
            likelihood = exp(-0.5 * (particles - z).^2 / R);
            weights = weights .* likelihood;
        end
        weights = weights / sum(weights);

        % Resample if effective sample size is too low
        Neff = 1 / sum(weights.^2);
        if wantDiag, dg.neff(k) = Neff; dg.resampled(k) = Neff < Np / 2; end
        if Neff < Np / 2
            particles = resample_particles(particles, weights);
            weights = (1/Np) * ones(Np, 1);
        end
    end

    xPF(k) = sum(particles .* weights);
end

if verbose
    fprintf('[SIR Table] Completed %d epochs\n', N);
end

end

function newParticles = resample_particles(oldParticles, weights)
Np = numel(oldParticles);
cdf = cumsum(weights);
newParticles = zeros(size(oldParticles));
step = 1/Np;
r = rand * step;
idx = 1;
for j = 1:Np
    thresh = r + (j-1) * step;
    while idx < Np && cdf(idx) < thresh
        idx = idx + 1;
    end
    newParticles(j) = oldParticles(idx);
end
end
