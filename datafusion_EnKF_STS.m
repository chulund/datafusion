function xhat_EnKF = datafusion_EnKF_STS(KalmanInput, params)
% DATAFUSION_ENKF_STS Ensemble Kalman Filter with STS weighting.
%
% Propagates an ensemble of state estimates using the DTC ratio model,
% with STS-weighted observations and fire-robustness screening.
%
% INPUT:
%   KalmanInput - 1xN struct array (from load_site_data)
%   params      - Struct with fields:
%       variance_base, Q_process, N_ens, noiseScale, covInfl,
%       weightCaps [him gk2a s7], kFire, deltaT_day, deltaT_night,
%       epsConsensus, trimPerc
%
% OUTPUT:
%   xhat_EnKF - Nx1 background temperature estimate (K)

variance_base = params.variance_base;
Q_process     = params.Q_process;
N_ens         = params.N_ens;
noiseScale    = params.noiseScale;
covInfl       = params.covInfl;
weightCap_him = params.weightCaps(1);
weightCap_gk2a= params.weightCaps(2);
weightCap_s7  = params.weightCaps(3);

DtcMIR = fillMissingDTC([KalmanInput.DtcMIR], [KalmanInput.Time]);
epochs = numel(KalmanInput);

% Find first valid epoch
hasValid = arrayfun(@(x) ...
    (~isnan(x.HimMIR)) || ...
    (~isempty(x.Gk2aMIR) && any(~isnan(x.Gk2aMIR))) || ...
    (~isempty(x.SentMIR_S7) && any(~isnan(x.SentMIR_S7))), KalmanInput);
firstValid = find(hasValid, 1);
if isempty(firstValid)
    error('datafusion_EnKF_STS: no valid measurements');
end

x0 = pickInitialValue(KalmanInput(firstValid));
x_ens = x0 + 0.1 * randn(N_ens, 1);

xhat_EnKF = NaN(epochs, 1);
xhat_EnKF(firstValid) = mean(x_ens);

isDay = @(t) (hour(t) >= 6 && hour(t) < 18);
dtThr = @(flagDay) params.deltaT_day * flagDay + params.deltaT_night * (~flagDay);

for k = firstValid+1 : epochs
    % Forecast
    if DtcMIR(k-1) ~= 0
        T = DtcMIR(k) / DtcMIR(k-1);
    else
        T = 1;
    end
    x_ens_pred = T * x_ens + sqrt(Q_process) * randn(N_ens, 1);

    % Consensus gate
    repHim = KalmanInput(k).HimMIR;
    use_firemask = KalmanInput(k).HimFMA == 0;
    gk2a_hasdata = ~isempty(KalmanInput(k).Gk2aMIR) && any(~isnan(KalmanInput(k).Gk2aMIR));
    if use_firemask && gk2a_hasdata
        repGK = mean(KalmanInput(k).Gk2aMIR, 'omitnan');
        gk2a_valid_pre = true;
    else
        repGK = NaN;
        gk2a_valid_pre = false;
    end
    repS7 = mean(KalmanInput(k).SentMIR_S7, 'omitnan');

    reps = [repHim repGK repS7];
    medRep = median(reps, 'omitnan');

    him_valid = ~isnan(repHim) && abs(repHim - medRep) <= params.epsConsensus;
    gk_valid  = gk2a_valid_pre && abs(repGK - medRep) <= params.epsConsensus;
    s7_valid  = ~isnan(repS7) && abs(repS7 - medRep) <= params.epsConsensus;

    z_all = [];
    R_all = [];
    flagDay = isDay(KalmanInput(k).Time);

    innovOK = @(meas, finalW) ...
        abs(meas - mean(x_ens_pred)) <= ...
        params.kFire * sqrt(var(x_ens_pred, 1) + (noiseScale * variance_base / finalW));

    totalCap = weightCap_him*him_valid + weightCap_gk2a*gk_valid + weightCap_s7*s7_valid;

    if totalCap > 0
        sensorShare_him = weightCap_him * him_valid / totalCap;
        sensorShare_gk  = weightCap_gk2a * gk_valid / totalCap;
        sensorShare_s7  = weightCap_s7 * s7_valid / totalCap;

        % Himawari
        if him_valid
            meas = repHim;
            if meas > DtcMIR(k) + dtThr(flagDay)
                % skip
            elseif ~innovOK(meas, sensorShare_him)
                % skip
            else
                z_all(end+1) = meas;
                R_all(end+1) = noiseScale * variance_base / sensorShare_him;
            end
        end

        % GK2A
        if gk_valid
            [z_gk, R_gk] = process_multi_pixel(KalmanInput(k), 'gk2a', ...
                sensorShare_gk, variance_base * noiseScale, ...
                DtcMIR(k), dtThr(flagDay), params.trimPerc, innovOK);
            z_all = [z_all z_gk];
            R_all = [R_all R_gk];
        end

        % Sentinel-3 S7
        if s7_valid
            [z_s7, R_s7] = process_multi_pixel(KalmanInput(k), 's7', ...
                sensorShare_s7, variance_base * noiseScale, ...
                DtcMIR(k), dtThr(flagDay), params.trimPerc, innovOK);
            z_all = [z_all z_s7];
            R_all = [R_all R_s7];
        end
    end

    % EnKF update
    if isempty(z_all)
        x_ens = x_ens_pred;
    else
        m = numel(z_all);
        Y_pred = repmat(x_ens_pred', m, 1);
        Z_pert = repmat(z_all(:), 1, N_ens) + diag(sqrt(R_all)) * randn(m, N_ens);
        x_bar = mean(x_ens_pred);
        y_bar = mean(Y_pred, 2);
        X_dev = x_ens_pred - x_bar;
        Y_dev = Y_pred - y_bar;
        P_xy = (1/(N_ens-1)) * (X_dev') * (Y_dev');
        P_yy = (1/(N_ens-1)) * (Y_dev * Y_dev') + diag(R_all);
        K_gain = P_xy / P_yy;
        x_ens = x_ens_pred + (K_gain * (Z_pert - Y_pred))';

        if covInfl ~= 1
            mu = mean(x_ens);
            x_ens = mu + covInfl * (x_ens - mu);
        end
    end

    xhat_EnKF(k) = mean(x_ens);
end
end

%% Helper: process multi-pixel sensor (GK2A or S7) with STS weighting
function [z_out, R_out] = process_multi_pixel(rec, sensorType, sensorShare, ...
        var_scaled, dtcVal, dtThresh, trimPerc, innovOK)

    z_out = [];
    R_out = [];

    if strcmp(sensorType, 'gk2a')
        vec = rec.Gk2aMIR(~isnan(rec.Gk2aMIR));
        indices = find(~isnan(rec.Gk2aMIR));
        lambda = 3.83;
        getLat = @(idx) rec.GK2ALat(idx);
        getLon = @(idx) rec.GK2ALong(idx);
        temporalW = 1;
    else % s7
        vec = rec.SentMIR_S7(~isnan(rec.SentMIR_S7));
        indices = find(~isnan(rec.SentMIR_S7));
        lambda = 3.74;
        getLat = @(idx) rec.SentLatS7(idx);
        getLon = @(idx) rec.SentLongS7(idx);
        if ~isnat(rec.SentTimeOri_S7)
            temporalW = datafusionfunction_time2weight(rec.SentTimeOri_S7 - rec.Time);
        else
            temporalW = 1;
        end
    end

    if isempty(vec), return; end

    % Trim
    if numel(vec) > 2
        [sortedVec, sortIdx] = sort(vec);
        drop = floor(trimPerc * numel(vec));
        keepIdx = (1+drop):(numel(vec)-drop);
        vec = sortedVec(keepIdx);
        indices = indices(sortIdx(keepIdx));
    end

    % STS weights
    raw_weights = zeros(size(vec));
    for i = 1:numel(vec)
        spectralW = datafusionfunction_spectral2weight(lambda, 0.22);
        dist_km = deg2km(distance(rec.HimLat, rec.HimLong, getLat(indices(i)), getLon(indices(i))));
        dist_px = dist_km / 1.4142;
        spatialW = datafusionfunction_distance2weight(dist_px);
        raw_weights(i) = spectralW * temporalW * spatialW;
    end

    sum_raw = sum(raw_weights);
    if sum_raw > 0
        final_weights = (raw_weights / sum_raw) * sensorShare;
    else
        final_weights = repmat(sensorShare / numel(vec), size(vec));
    end

    for i = 1:numel(vec)
        if vec(i) <= dtcVal + dtThresh && innovOK(vec(i), final_weights(i))
            z_out(end+1) = vec(i);
            R_out(end+1) = var_scaled / final_weights(i);
        end
    end
end

function x0 = pickInitialValue(rec)
    if ~isnan(rec.HimMIR)
        x0 = rec.HimMIR;
    elseif ~isempty(rec.Gk2aMIR) && any(~isnan(rec.Gk2aMIR))
        x0 = rec.Gk2aMIR(find(~isnan(rec.Gk2aMIR), 1));
    elseif ~isempty(rec.SentMIR_S7) && any(~isnan(rec.SentMIR_S7))
        x0 = rec.SentMIR_S7(find(~isnan(rec.SentMIR_S7), 1));
    else
        error('No usable initial measurement');
    end
end
