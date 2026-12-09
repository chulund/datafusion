function [xhat, dg] = datafusion_KF_STS_table(FT, pars, verbose)
%% datafusion_KF_STS_table - Table-based Kalman Filter with STS weighting
%
% Optimized version that uses pre-computed FusionTable (FT) from
% create_fusion_table.m. Minimal overhead inside the main loop.
%
% Input:
%   FT      - FusionTable struct from create_fusion_table
%   pars    - Struct with tuning parameters:
%             variance_base, Qww, H_sys, weightCaps, kFire,
%             deltaT_day, deltaT_night, epsConsensus, trimPerc
%   verbose - (optional) Print timing info (default: false)
%
% Output:
%   xhat    - Estimated background temperature (Nx1)
%   dg      - (optional) per-epoch diagnostics: fcstMean, fcstVar, Rahi,
%             pitAhi, gainTot (sum of gains)

if nargin < 3, verbose = false; end
wantDiag = nargout > 1;
if verbose, totalTic = tic; end

%% ========== PARAMETER EXTRACTION ==========
variance_base = pars.variance_base;
Qww = pars.Qww;
H_sys = pars.H_sys;
kFire = pars.kFire;
deltaT_day = pars.deltaT_day;
deltaT_night = pars.deltaT_night;
epsConsensus = pars.epsConsensus;
trimPerc = pars.trimPerc;

% Weight caps
if isfield(pars, 'weightCaps') && ~isempty(pars.weightCaps)
    weightCap_him = pars.weightCaps(1);
    weightCap_gk2a = pars.weightCaps(2);
    weightCap_s7 = pars.weightCaps(3);
else
    weightCap_him = 0.17085;
    weightCap_gk2a = 0.5002;
    weightCap_s7 = 0.32845;
end

%% ========== PRE-COMPUTE DERIVED VALUES ==========
if verbose, fprintf('[KF-Table] Pre-computing derived values...'); stepTic = tic; end

N = FT.N;
Qmm = H_sys * Qww * H_sys;

% DeltaT threshold per epoch (day/night dependent)
deltaT_vec = deltaT_night * ones(N, 1);
deltaT_vec(FT.isDay) = deltaT_day;

% DTC limit per epoch
dtc_limit = FT.DtcMIR + deltaT_vec;

if verbose, fprintf(' %.3fs\n', toc(stepTic)); end

%% ========== INITIALIZE STATE ==========
xhat = zeros(N, 1);
Qxx = 0.0001;
if isfield(pars, 'P0') && ~isempty(pars.P0), Qxx = pars.P0; end
shareAfter = isfield(pars, 'shareAfterConsensus') && pars.shareAfterConsensus;
dg = struct();
if wantDiag
    for f = {'fcstMean', 'fcstVar', 'Rahi', 'pitAhi', 'gainTot'}, dg.(f{1}) = NaN(N, 1); end
end

% Find first valid Himawari measurement
firstValid = find(~isnan(FT.HimMIR), 1);
if isempty(firstValid)
    xhat(:) = NaN;
    return;
end
xhat(1) = FT.HimMIR(firstValid);

%% ========== MAIN LOOP ==========
if verbose, fprintf('[KF-Table] Running main loop (N=%d)...', N); stepTic = tic; end

for k = 2:N
    %% --- State Prediction ---
    T = FT.DtcRatio(k);
    xhat_pred = T * xhat(k-1);
    Qxx_pred = T^2 * Qxx + Qmm;
    if wantDiag, dg.fcstMean(k) = xhat_pred; dg.fcstVar(k) = Qxx_pred; end

    %% --- Gather Measurements ---
    meas_him = FT.HimMIR(k);
    him_valid = ~isnan(meas_him);
    use_firemask = (FT.HimFMA(k) == 0);
    
    % Himawari Raw Weight (Reference)
    if isfield(FT, 'W_spectral_him')
        w_raw_him = FT.W_spectral_him; 
    else
        w_raw_him = 1.0; 
    end

    % GK2A: Extract valid pixels using pre-computed mask
    gk_mask = FT.Gk2aValid(k, :);
    if use_firemask && any(gk_mask)
        meas_gk = FT.Gk2aMIR(k, gk_mask);
        w_raw_gk = FT.W_raw_gk2a(k, gk_mask);
    else
        meas_gk = [];
        w_raw_gk = [];
    end
    gk_valid = ~isempty(meas_gk);

    % S7: Extract valid pixels
    s7_mask = FT.S7Valid(k, :);
    if any(s7_mask)
        meas_s7 = FT.S7MIR(k, s7_mask);
        w_raw_s7 = FT.W_raw_s7(k, s7_mask);
    else
        meas_s7 = [];
        w_raw_s7 = [];
    end
    s7_valid = ~isempty(meas_s7);

    %% --- Skip if no valid data ---
    if ~him_valid && ~gk_valid && ~s7_valid
        xhat(k) = xhat_pred;
        Qxx = Qxx_pred;
        continue;
    end

    %% --- Sensor Shares (Modified for True Uncapped) ---
    if isfield(pars, 'trueUncapped') && pars.trueUncapped
        % Sum of raw weights for each sensor (implicitly handles 4x GK vs 1x Him)
        W_sum_him = sum(w_raw_him);
        W_sum_gk  = sum(w_raw_gk);
        W_sum_s7  = sum(w_raw_s7);
        
        totalWeight = W_sum_him + W_sum_gk + W_sum_s7;
        
        if totalWeight == 0
            xhat(k) = xhat_pred;
            Qxx = Qxx_pred;
            continue;
        end
        
        share_him = W_sum_him / totalWeight;
        share_gk  = W_sum_gk  / totalWeight;
        share_s7  = W_sum_s7  / totalWeight;
    else
        % Standard Capped Logic (Instrument-Level Balance)
        totalCap = weightCap_him*him_valid + weightCap_gk2a*gk_valid + weightCap_s7*s7_valid;
        if totalCap == 0
            xhat(k) = xhat_pred;
            Qxx = Qxx_pred;
            continue;
        end

        share_him = weightCap_him * him_valid / totalCap;
        share_gk = weightCap_gk2a * gk_valid / totalCap;
        share_s7 = weightCap_s7 * s7_valid / totalCap;
    end

    %% --- Consensus Check ---
    reps = [];
    if him_valid, reps(end+1) = meas_him; end
    if gk_valid, reps(end+1) = mean(meas_gk); end
    if s7_valid, reps(end+1) = mean(meas_s7); end
    medRep = median(reps);

    ok_him = ~him_valid || (abs(meas_him - medRep) <= epsConsensus);
    ok_gk = ~gk_valid || (abs(mean(meas_gk) - medRep) <= epsConsensus);
    ok_s7 = ~s7_valid || (abs(mean(meas_s7) - medRep) <= epsConsensus);

    % Optional: share caps among the sensors that passed consensus, as in
    % the EnKF, SIR and 4D-Var implementations
    if shareAfter && ~(isfield(pars, 'trueUncapped') && pars.trueUncapped)
        vH = him_valid && ok_him; vG = gk_valid && ok_gk; vS = s7_valid && ok_s7;
        totalCap = weightCap_him*vH + weightCap_gk2a*vG + weightCap_s7*vS;
        if totalCap > 0
            share_him = weightCap_him * vH / totalCap;
            share_gk = weightCap_gk2a * vG / totalCap;
            share_s7 = weightCap_s7 * vS / totalCap;
        end
    end

    %% --- Build Measurement Vector ---
    z = [];
    Rvec = [];
    limit_k = dtc_limit(k);

    % Predictive check of AHI before the temperature and innovation gates
    if wantDiag && him_valid && ok_him
        dg.Rahi(k) = variance_base / share_him;
        dg.pitAhi(k) = 0.5 * erfc(-(meas_him - xhat_pred) / sqrt(2 * (Qxx_pred + dg.Rahi(k))));
    end

    % --- Himawari ---
    if him_valid && ok_him && meas_him <= limit_k
        final_w = share_him; % Himawari is single pixel, weight = share
        innov = meas_him - xhat_pred;
        S_innov = Qxx_pred + variance_base / final_w;
        if abs(innov) <= kFire * sqrt(S_innov)
            z(end+1) = meas_him;
            Rvec(end+1) = variance_base / final_w;
        end
    end

    % --- GK2A ---
    if gk_valid && ok_gk
        % Trim outliers
        vec = meas_gk;
        w_vec = w_raw_gk;
        if numel(vec) > 2
            [sorted_vec, sort_idx] = sort(vec);
            drop = floor(trimPerc * numel(vec));
            keep_idx = (1+drop):(numel(vec)-drop);
            vec = sorted_vec(keep_idx);
            w_vec = w_raw_gk(sort_idx(keep_idx));
        end

        % Normalize weights to sum to share
        sum_w = sum(w_vec);
        if sum_w > 0
            final_w_gk = (w_vec / sum_w) * share_gk;
        else
            final_w_gk = repmat(share_gk / numel(vec), 1, numel(vec));
        end

        % Add valid measurements
        for j = 1:numel(vec)
            val = vec(j);
            if val <= limit_k
                innov = val - xhat_pred;
                S_innov = Qxx_pred + variance_base / final_w_gk(j);
                if abs(innov) <= kFire * sqrt(S_innov)
                    z(end+1) = val;
                    Rvec(end+1) = variance_base / final_w_gk(j);
                end
            end
        end
    end

    % --- S7 ---
    if s7_valid && ok_s7
        vec = meas_s7;
        w_vec = w_raw_s7;
        if numel(vec) > 2
            [sorted_vec, sort_idx] = sort(vec);
            drop = floor(trimPerc * numel(vec));
            keep_idx = (1+drop):(numel(vec)-drop);
            vec = sorted_vec(keep_idx);
            w_vec = w_raw_s7(sort_idx(keep_idx));
        end

        sum_w = sum(w_vec);
        if sum_w > 0
            final_w_s7 = (w_vec / sum_w) * share_s7;
        else
            final_w_s7 = repmat(share_s7 / numel(vec), 1, numel(vec));
        end

        for j = 1:numel(vec)
            val = vec(j);
            if val <= limit_k
                innov = val - xhat_pred;
                S_innov = Qxx_pred + variance_base / final_w_s7(j);
                if abs(innov) <= kFire * sqrt(S_innov)
                    z(end+1) = val;
                    Rvec(end+1) = variance_base / final_w_s7(j);
                end
            end
        end
    end

    %% --- Kalman Update ---
    if isempty(z)
        xhat(k) = xhat_pred;
        Qxx = Qxx_pred;
    else
        nz = numel(z);
        H = ones(nz, 1);
        R = diag(Rvec);
        S_mat = H * (Qxx_pred * H') + R;
        K = (Qxx_pred * H') / S_mat;

        z = z(:);
        innov_vec = z - H * xhat_pred;
        xhat(k) = xhat_pred + K * innov_vec;
        Qxx = (1 - K * H) * Qxx_pred;
        if wantDiag, dg.gainTot(k) = sum(K); end
    end
end

if verbose, fprintf(' %.3fs\n', toc(stepTic)); end
if verbose, fprintf('[KF-Table] Total execution time: %.3fs\n', toc(totalTic)); end

end
