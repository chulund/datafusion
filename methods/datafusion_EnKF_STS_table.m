function [xhat_EnKF, dg] = datafusion_EnKF_STS_table(FT, pars, verbose)
% datafusion_EnKF_STS_table — Table-based EnKF with pre-computed STS weights
%
% Works on the fixed-size arrays of a FusionTable (create_fusion_table.m).
% Uses pre-computed STS weights from FT to avoid repeated calculations.
%
% Inputs:
%   FT      - FusionTable struct from create_fusion_table
%   pars    - Parameter struct with tunable fields. Optional field:
%             seed - RNG seed applied at the start (default: none)
%   verbose - Boolean for debug output
%
% Outputs:
%   xhat_EnKF - Estimated state (Nx1)
%   dg        - (optional) per-epoch diagnostics: fcstMean, fcstVar (ensemble
%               spread), Rahi, pitAhi, gainTot (sum of gains), anaVar

if nargin < 3, verbose = false; end
if isfield(pars, 'seed') && ~isempty(pars.seed), rng(pars.seed, 'twister'); end
wantDiag = nargout > 1;

%% ========== EXTRACT PARAMETERS ==========
N_ens         = pars.N_ens;
variance_base = pars.variance_base;
Q_process     = pars.Q_process;
noiseScale    = pars.noiseScale;
covInfl       = pars.covInfl;
kFire         = pars.kFire;
deltaT_day    = pars.deltaT_day;
deltaT_night  = pars.deltaT_night;
epsConsensus  = pars.epsConsensus;
trimPerc      = pars.trimPerc;

% Weight caps
if isfield(pars, 'weightCaps') && ~isempty(pars.weightCaps)
    weightCap_him  = pars.weightCaps(1);
    weightCap_gk2a = pars.weightCaps(2);
    weightCap_s7   = pars.weightCaps(3);
else
    weightCap_him = 0.25; weightCap_gk2a = 0.25; weightCap_s7 = 0.50;
end

%% ========== EXTRACT FROM FUSION TABLE ==========
N = FT.N;
DtcMIR = FT.DtcMIR;
T_ratio = FT.T_ratio;
isDay = FT.isDay;

% Himawari data
HimMIR = FT.HimMIR;
HimFMA = FT.HimFMA;

% Pre-computed STS weights (NxP and NxQ matrices)
Gk2aMIR = FT.Gk2aMIR;       % NxP matrix
W_raw_gk2a = FT.W_raw_gk2a; % NxP matrix
P = FT.P;  % max GK2A pixels

S7MIR = FT.S7MIR;           % NxQ matrix
W_raw_s7 = FT.W_raw_s7;     % NxQ matrix
Q_s7 = FT.Q;  % max S7 pixels

%% ========== FIND FIRST VALID EPOCH ==========
hasValid = ~isnan(HimMIR) | any(~isnan(Gk2aMIR), 2) | any(~isnan(S7MIR), 2);
firstValid = find(hasValid, 1);
if isempty(firstValid)
    error('datafusion_EnKF_STS_table: no valid measurements');
end

%% ========== INITIALIZE ENSEMBLE ==========
if ~isnan(HimMIR(firstValid))
    x0 = HimMIR(firstValid);
elseif any(~isnan(Gk2aMIR(firstValid,:)))
    x0 = Gk2aMIR(firstValid, find(~isnan(Gk2aMIR(firstValid,:)), 1));
else
    x0 = S7MIR(firstValid, find(~isnan(S7MIR(firstValid,:)), 1));
end

s0 = 0.1;
if isfield(pars, 'P0') && ~isempty(pars.P0), s0 = sqrt(pars.P0); end
x_ens = x0 + s0 * randn(N_ens, 1);
xhat_EnKF = NaN(N, 1);
xhat_EnKF(firstValid) = mean(x_ens);
dg = struct();
if wantDiag
    for f = {'fcstMean', 'fcstVar', 'Rahi', 'pitAhi', 'gainTot', 'anaVar'}, dg.(f{1}) = NaN(N, 1); end
end

%% ========== MAIN LOOP ==========
for k = firstValid+1 : N
    %% (A) FORECAST
    x_ens_pred = T_ratio(k) * x_ens + sqrt(Q_process) * randn(N_ens, 1);
    x_pred_mean = mean(x_ens_pred);
    x_pred_var = var(x_ens_pred, 1);
    if wantDiag, dg.fcstMean(k) = x_pred_mean; dg.fcstVar(k) = x_pred_var; end

    %% (B) CONSENSUS CHECK
    flagDay = isDay(k);
    dtThr = deltaT_day * flagDay + deltaT_night * (~flagDay);

    % Representative values
    meas_him = HimMIR(k);

    % GK2A: check fire mask and get mean
    gk_mask = ~isnan(Gk2aMIR(k,:));
    use_firemask = (HimFMA(k) == 0);
    if use_firemask && any(gk_mask)
        meas_gk = mean(Gk2aMIR(k, gk_mask), 'omitnan');
        gk_hasdata = true;
    else
        meas_gk = NaN;
        gk_hasdata = false;
    end

    % S7: get mean
    s7_mask = ~isnan(S7MIR(k,:));
    meas_s7 = mean(S7MIR(k, s7_mask), 'omitnan');

    % Median consensus
    reps = [meas_him, meas_gk, meas_s7];
    medRep = median(reps, 'omitnan');

    him_valid = ~isnan(meas_him) && abs(meas_him - medRep) <= epsConsensus;
    gk_valid  = gk_hasdata && abs(meas_gk - medRep) <= epsConsensus;
    s7_valid  = ~isnan(meas_s7) && abs(meas_s7 - medRep) <= epsConsensus;

    %% (C) BUILD MEASUREMENTS USING PRE-COMPUTED WEIGHTS
    z_all = [];
    R_all = [];

    totalCap = weightCap_him*him_valid + weightCap_gk2a*gk_valid + weightCap_s7*s7_valid;

    if totalCap > 0
        sensorShare_him = weightCap_him * him_valid / totalCap;
        sensorShare_gk  = weightCap_gk2a * gk_valid / totalCap;
        sensorShare_s7  = weightCap_s7 * s7_valid / totalCap;

        % Innovation gate function
        innovOK = @(meas, fw) abs(meas - x_pred_mean) <= kFire * sqrt(x_pred_var + noiseScale * variance_base / fw);

        %% --- HIMAWARI ---
        if him_valid
            final_w = sensorShare_him;
            if wantDiag  % predictive check before the temperature and innovation gates
                dg.Rahi(k) = noiseScale * variance_base / final_w;
                dg.pitAhi(k) = mean(0.5 * erfc(-(meas_him - x_ens_pred) ./ sqrt(2 * dg.Rahi(k))));
            end
            if meas_him <= DtcMIR(k) + dtThr && innovOK(meas_him, final_w)
                z_all(end+1) = meas_him;
                R_all(end+1) = noiseScale * variance_base / final_w;
            end
        end

        %% --- GK2A (pre-computed weights) ---
        if gk_valid
            % Get valid measurements and weights
            meas_vec = Gk2aMIR(k, gk_mask);
            w_raw_vec = W_raw_gk2a(k, gk_mask);

            % Trim outliers
            n_gk = numel(meas_vec);
            if n_gk > 2
                [sorted_meas, sortIdx] = sort(meas_vec);
                drop = floor(trimPerc * n_gk);
                keepIdx = (1+drop):(n_gk-drop);
                meas_vec = sorted_meas(keepIdx);
                w_raw_vec = w_raw_vec(sortIdx(keepIdx));
            end

            % Normalize weights
            sum_raw = sum(w_raw_vec);
            if sum_raw > 0
                final_weights = (w_raw_vec / sum_raw) * sensorShare_gk;
            else
                final_weights = repmat(sensorShare_gk / numel(meas_vec), size(meas_vec));
            end

            % Check each measurement
            for i = 1:numel(meas_vec)
                vv = meas_vec(i);
                fw = final_weights(i);
                if vv <= DtcMIR(k) + dtThr && innovOK(vv, fw)
                    z_all(end+1) = vv;
                    R_all(end+1) = noiseScale * variance_base / fw;
                end
            end
        end

        %% --- SENTINEL-3 S7 (pre-computed weights) ---
        if s7_valid
            % Get valid measurements and weights
            meas_vec = S7MIR(k, s7_mask);
            w_raw_vec = W_raw_s7(k, s7_mask);

            % Trim outliers
            n_s7 = numel(meas_vec);
            if n_s7 > 2
                [sorted_meas, sortIdx] = sort(meas_vec);
                drop = floor(trimPerc * n_s7);
                keepIdx = (1+drop):(n_s7-drop);
                meas_vec = sorted_meas(keepIdx);
                w_raw_vec = w_raw_vec(sortIdx(keepIdx));
            end

            % Normalize weights
            sum_raw = sum(w_raw_vec);
            if sum_raw > 0
                final_weights = (w_raw_vec / sum_raw) * sensorShare_s7;
            else
                final_weights = repmat(sensorShare_s7 / numel(meas_vec), size(meas_vec));
            end

            % Check each measurement
            for i = 1:numel(meas_vec)
                vv = meas_vec(i);
                fw = final_weights(i);
                if vv <= DtcMIR(k) + dtThr && innovOK(vv, fw)
                    z_all(end+1) = vv;
                    R_all(end+1) = noiseScale * variance_base / fw;
                end
            end
        end
    end

    %% (D) ENKF UPDATE
    if isempty(z_all)
        x_ens = x_ens_pred;
    else
        m = numel(z_all);
        Y_pred = repmat(x_ens_pred', m, 1);
        Z_pert = repmat(z_all(:), 1, N_ens) + diag(sqrt(R_all)) * randn(m, N_ens);

        y_bar = mean(Y_pred, 2);
        x_bar = mean(x_ens_pred);
        X_dev = x_ens_pred - x_bar;
        Y_dev = Y_pred - y_bar;
        P_xy  = (1/(N_ens-1)) * (X_dev') * (Y_dev');
        P_yy  = (1/(N_ens-1)) * (Y_dev * Y_dev') + diag(R_all);
        K_gain = P_xy / P_yy;
        x_ens = x_ens_pred + (K_gain * (Z_pert - Y_pred))';

        % Covariance inflation
        if covInfl ~= 1
            mu = mean(x_ens);
            x_ens = mu + covInfl * (x_ens - mu);
        end
        if wantDiag, dg.gainTot(k) = sum(K_gain); dg.anaVar(k) = var(x_ens, 1); end
    end

    xhat_EnKF(k) = mean(x_ens);
end

if verbose
    fprintf('[EnKF Table] Completed %d epochs\n', N);
end

end
