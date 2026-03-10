function xhat = datafusion_KF_STS(KalmanInput, params)
% DATAFUSION_KF_STS Standard Kalman Filter with STS weighting.
%
% Sequentially assimilates multi-sensor MIR brightness temperatures using
% a DTC ratio forecast model, Spatio-Temporal-Spectral (STS) weighting,
% and fire-robustness screening gates.
%
% INPUT:
%   KalmanInput - 1xN struct array (from load_site_data)
%   params      - Struct with fields:
%       variance_base, Qww, H_sys, weightCaps [him gk2a s7],
%       kFire, deltaT_day, deltaT_night, epsConsensus, trimPerc
%
% OUTPUT:
%   xhat - Nx1 background temperature estimate (K)

% Unpack parameters
variance_base = params.variance_base;
Qww           = params.Qww;
H_sys         = params.H_sys;
weightCap_him = params.weightCaps(1);
weightCap_gk2a= params.weightCaps(2);
weightCap_s7  = params.weightCaps(3);
kFire         = params.kFire;
deltaT_day    = params.deltaT_day;
deltaT_night  = params.deltaT_night;
epsConsensus  = params.epsConsensus;
trimPerc      = params.trimPerc;

% Pre-compute DTC
DtcMIR = fillMissingDTC([KalmanInput.DtcMIR], [KalmanInput.Time]);
epochs = numel(KalmanInput);
xhat   = zeros(1, epochs);
Qxx    = 0.0001;
Qmm    = H_sys * Qww * H_sys';

% Initialise from first valid Himawari measurement
firstValid = find(~isnan([KalmanInput.HimMIR]), 1);
if isempty(firstValid), error('No valid Himawari measurement'); end
xhat(1) = KalmanInput(firstValid).HimMIR;

isDay = @(t) (hour(t) >= 6 && hour(t) < 18);

for k = 2:epochs
    % --- Prediction ---
    if DtcMIR(k-1) ~= 0
        T = DtcMIR(k) / DtcMIR(k-1);
    else
        T = 1;
    end
    xhat_pred = T * xhat(k-1);
    Qxx_pred  = T^2 * Qxx + Qmm;

    % --- Gather measurements ---
    meas_him = KalmanInput(k).HimMIR;
    use_firemask = KalmanInput(k).HimFMA == 0;

    gk2a_data = KalmanInput(k).Gk2aMIR;
    valid_gk2a_idx = find(~isnan(gk2a_data));
    if use_firemask && ~isempty(valid_gk2a_idx)
        meas_gk = gk2a_data(valid_gk2a_idx);
    else
        meas_gk = [];
        valid_gk2a_idx = [];
    end

    meas_s7 = KalmanInput(k).SentMIR_S7;
    valid_s7_idx = find(~isnan(meas_s7));
    if ~isempty(valid_s7_idx)
        meas_s7 = meas_s7(valid_s7_idx);
        if iscolumn(meas_s7), meas_s7 = meas_s7.'; end
    else
        meas_s7 = [];
    end

    % No valid data -> time update only
    if isnan(meas_him) && isempty(meas_gk) && isempty(meas_s7)
        xhat(k) = xhat_pred;
        Qxx = Qxx_pred;
        continue;
    end

    % --- Sensor shares ---
    him_valid = ~isnan(meas_him);
    gk_valid  = ~isempty(meas_gk);
    s7_valid  = ~isempty(meas_s7);

    totalCap = weightCap_him*him_valid + weightCap_gk2a*gk_valid + weightCap_s7*s7_valid;
    if totalCap == 0
        xhat(k) = xhat_pred; Qxx = Qxx_pred; continue;
    end

    sensorShare_him = weightCap_him * him_valid / totalCap;
    sensorShare_gk  = weightCap_gk2a * gk_valid / totalCap;
    sensorShare_s7  = weightCap_s7 * s7_valid / totalCap;

    % --- Consensus gate ---
    reps = [];
    if him_valid, reps(end+1) = meas_him; end
    if gk_valid,  reps(end+1) = mean(meas_gk); end
    if s7_valid,  reps(end+1) = mean(meas_s7); end
    medRep = median(reps, 'omitnan');

    ok_him = ~(him_valid && abs(meas_him - medRep) > epsConsensus);
    ok_gk  = ~(gk_valid  && abs(mean(meas_gk) - medRep) > epsConsensus);
    ok_s7  = ~(s7_valid  && abs(mean(meas_s7) - medRep) > epsConsensus);

    z = [];
    Rvec = [];
    deltaT = deltaT_day * isDay(KalmanInput(k).Time) + ...
             deltaT_night * ~isDay(KalmanInput(k).Time);

    % --- Himawari ---
    if him_valid && ok_him
        if meas_him <= DtcMIR(k) + deltaT
            final_w_him = sensorShare_him;
            innov = meas_him - xhat_pred;
            S = Qxx_pred + variance_base / final_w_him;
            if abs(innov) <= kFire * sqrt(S)
                z(end+1) = meas_him;
                Rvec(end+1) = variance_base / final_w_him;
            end
        end
    end

    % --- GK2A ---
    if gk_valid && ok_gk
        vec = meas_gk;
        indices = valid_gk2a_idx;
        if numel(vec) > 2
            [sortedVec, sortIdx] = sort(vec);
            drop = floor(trimPerc * numel(vec));
            keepIdx = (1+drop):(numel(vec)-drop);
            vec = sortedVec(keepIdx);
            indices = indices(sortIdx(keepIdx));
        end

        raw_weights_gk = zeros(size(vec));
        for i = 1:numel(vec)
            idxPix = indices(i);
            spectral = datafusionfunction_spectral2weight(3.83, 0.22);
            lat_gk = KalmanInput(k).GK2ALat(idxPix);
            lon_gk = KalmanInput(k).GK2ALong(idxPix);
            dist_km = deg2km(distance(KalmanInput(k).HimLat, KalmanInput(k).HimLong, lat_gk, lon_gk));
            dist_px = dist_km / 1.4142;
            raw_weights_gk(i) = spectral * datafusionfunction_distance2weight(dist_px);
        end
        sum_raw = sum(raw_weights_gk);
        if sum_raw > 0
            final_weights_gk = (raw_weights_gk / sum_raw) * sensorShare_gk;
        else
            final_weights_gk = repmat(sensorShare_gk / numel(vec), size(vec));
        end

        for i = 1:numel(vec)
            if vec(i) <= DtcMIR(k) + deltaT
                innov = vec(i) - xhat_pred;
                S = Qxx_pred + variance_base / final_weights_gk(i);
                if abs(innov) <= kFire * sqrt(S)
                    z(end+1) = vec(i);
                    Rvec(end+1) = variance_base / final_weights_gk(i);
                end
            end
        end
    end

    % --- Sentinel-3 S7 ---
    if s7_valid && ok_s7
        vec = meas_s7;
        indices = valid_s7_idx;
        if numel(vec) > 2
            [sortedVec, sortIdx] = sort(vec);
            drop = floor(trimPerc * numel(vec));
            keepIdx = (1+drop):(numel(vec)-drop);
            vec = sortedVec(keepIdx);
            indices = indices(sortIdx(keepIdx));
        end

        raw_weights_s7 = zeros(size(vec));
        for i = 1:numel(vec)
            idxPix = indices(i);
            spectral = datafusionfunction_spectral2weight(3.74, 0.22);
            if isfield(KalmanInput, 'SentTimeOri_S7') && ~isnat(KalmanInput(k).SentTimeOri_S7)
                t_diff = KalmanInput(k).SentTimeOri_S7 - KalmanInput(k).Time;
                temporal = datafusionfunction_time2weight(t_diff);
            else
                temporal = 1;
            end
            lat_s7 = KalmanInput(k).SentLatS7(idxPix);
            lon_s7 = KalmanInput(k).SentLongS7(idxPix);
            dist_km = deg2km(distance(KalmanInput(k).HimLat, KalmanInput(k).HimLong, lat_s7, lon_s7));
            dist_px = dist_km / 1.4142;
            raw_weights_s7(i) = spectral * temporal * datafusionfunction_distance2weight(dist_px);
        end
        sum_raw = sum(raw_weights_s7);
        if sum_raw > 0
            final_weights_s7 = (raw_weights_s7 / sum_raw) * sensorShare_s7;
        else
            final_weights_s7 = repmat(sensorShare_s7 / numel(vec), size(vec));
        end

        for i = 1:numel(vec)
            if vec(i) <= DtcMIR(k) + deltaT
                innov = vec(i) - xhat_pred;
                S = Qxx_pred + variance_base / final_weights_s7(i);
                if abs(innov) <= kFire * sqrt(S)
                    z(end+1) = vec(i);
                    Rvec(end+1) = variance_base / final_weights_s7(i);
                end
            end
        end
    end

    % --- Kalman update ---
    if isempty(z)
        xhat(k) = xhat_pred;
        Qxx = Qxx_pred;
    else
        H = ones(numel(z), 1);
        R = diag(Rvec);
        S = H * Qxx_pred * H' + R;
        K = Qxx_pred * H' / S;
        z = z(:);
        xhat(k) = xhat_pred + K * (z - H * xhat_pred);
        Qxx = (1 - K * H) * Qxx_pred;
    end
end

xhat = xhat.';
end
