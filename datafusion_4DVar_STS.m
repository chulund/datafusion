function x_opt_global = datafusion_4DVar_STS(KalmanInput, params)
% DATAFUSION_4DVAR_STS Weak-constraint 4D-Var with STS weighting.
%
% Estimates the optimal background temperature trajectory by minimising a
% cost function over short windows, balancing DTC forecast and multi-sensor
% observations weighted by STS scheme.
%
% INPUT:
%   KalmanInput - 1xN struct array (from load_site_data)
%   params      - Struct with fields:
%       variance_base, Q_base, stepSize, maxIters, Nw,
%       weightCaps [him gk2a s7], kFire, deltaT_day, deltaT_night,
%       epsConsensus, trimPerc
%
% OUTPUT:
%   x_opt_global - Nx1 background temperature estimate (K)

Nw = params.Nw;
maxIters = params.maxIters;
stepSize = params.stepSize;

% Pre-compute DTC and transition ratio
DtcMIR = fillMissingDTC([KalmanInput.DtcMIR], [KalmanInput.Time]);
epochs = numel(KalmanInput);

T_ratio = ones(epochs, 1);
for k = 2:epochs
    if DtcMIR(k-1) ~= 0
        T_ratio(k) = DtcMIR(k) / DtcMIR(k-1);
    end
end

% Build measurements with STS weighting
[z_all, R_all] = build_measurements(KalmanInput, DtcMIR, epochs, params);

% Initialise
x_opt_global = zeros(epochs+1, 1);
x_opt_global(1) = pickInitialValue(KalmanInput(1));

if Nw == -1
    winStarts = 1; winEnds = epochs;
else
    winStarts = 1:Nw:epochs;
    winEnds = min(winStarts + (Nw-1), epochs);
end
prevEndEpoch = 0;

% Main window loop
for iWin = 1:numel(winStarts)
    kStart = winStarts(iWin);
    kEnd = winEnds(iWin);
    Nwin = kEnd - kStart + 1;

    x_guess = zeros(Nwin+1, 1);
    if iWin == 1
        x_guess(1) = x_opt_global(1);
    else
        x_guess(1) = x_opt_global(prevEndEpoch+1);
    end
    for kk = 1:Nwin
        x_guess(kk+1) = T_ratio(kStart+kk-1) * x_guess(kk);
    end

    z_sub = z_all(kStart:kEnd);
    R_sub = R_all(kStart:kEnd);
    T_sub = T_ratio(kStart:kEnd);

    x_opt = x_guess;
    for iter = 1:maxIters
        [~, gradJ] = costFunction_Weak4DVar(x_opt, z_sub, R_sub, T_sub, params.Q_base);
        x_opt = x_opt - stepSize * gradJ;
    end

    x_opt_global(kStart:kEnd+1) = x_opt;
    prevEndEpoch = kEnd;
end
x_opt_global = x_opt_global(2:end);
end

%% Cost function and gradient for weak-constraint 4D-Var
function [Jval, gradJ] = costFunction_Weak4DVar(xVec, z_all, R_all, T_ratio, Qvar)
    n = numel(xVec);
    Jval = 0;
    gradJ = zeros(n, 1);
    epochsWindow = n - 1;

    for k = 1:epochsWindow
        xm = xVec(k+1);
        zK = z_all{k};
        Rk = R_all{k};
        for ii = 1:numel(zK)
            diff = xm - zK(ii);
            Jval = Jval + 0.5 * diff^2 / Rk(ii);
            gradJ(k+1) = gradJ(k+1) + diff / Rk(ii);
        end
    end

    for k = 2:epochsWindow
        diff = xVec(k+1) - T_ratio(k) * xVec(k);
        Jval = Jval + 0.5 * diff^2 / Qvar;
        gradJ(k+1) = gradJ(k+1) + diff / Qvar;
        gradJ(k) = gradJ(k) - T_ratio(k) * diff / Qvar;
    end
end

%% Build measurements with STS weighting and fire-robustness gates
function [z_all, R_all] = build_measurements(KalmanInput, DtcMIR, epochs, params)
    cap_him  = params.weightCaps(1);
    cap_gk2a = params.weightCaps(2);
    cap_s7   = params.weightCaps(3);
    variance_base = params.variance_base;

    z_all = cell(1, epochs);
    R_all = cell(1, epochs);

    isDay = @(t) (hour(t) >= 6 && hour(t) < 18);
    dtThr = @(flagDay) params.deltaT_day*flagDay + params.deltaT_night*(~flagDay);

    for k = 1:epochs
        flagDay = isDay(KalmanInput(k).Time);
        repHim = KalmanInput(k).HimMIR;
        useFmask = KalmanInput(k).HimFMA == 0;
        gk_has = ~isempty(KalmanInput(k).Gk2aMIR) && any(~isnan(KalmanInput(k).Gk2aMIR));
        if useFmask && gk_has
            repGK = mean(KalmanInput(k).Gk2aMIR, 'omitnan');
            gk_valid_pre = true;
        else
            repGK = NaN;
            gk_valid_pre = false;
        end
        repS7 = mean(KalmanInput(k).SentMIR_S7, 'omitnan');
        reps = [repHim repGK repS7];
        medRep = median(reps, 'omitnan');

        him_valid = ~isnan(repHim) && abs(repHim-medRep) <= params.epsConsensus;
        gk_valid  = gk_valid_pre && abs(repGK-medRep) <= params.epsConsensus;
        s7_valid  = ~isnan(repS7) && abs(repS7-medRep) <= params.epsConsensus;

        totalCap = cap_him*him_valid + cap_gk2a*gk_valid + cap_s7*s7_valid;
        if totalCap == 0
            z_all{k} = []; R_all{k} = []; continue;
        end

        share_him  = cap_him * him_valid / totalCap;
        share_gk2a = cap_gk2a * gk_valid / totalCap;
        share_s7   = cap_s7 * s7_valid / totalCap;

        z_meas = []; R_meas = [];

        % Himawari
        if him_valid
            if repHim <= DtcMIR(k) + dtThr(flagDay)
                fw = share_him;
                if abs(repHim - DtcMIR(k)) <= params.kFire * sqrt(variance_base / fw)
                    z_meas(end+1) = repHim;
                    R_meas(end+1) = variance_base / fw;
                end
            end
        end

        % GK2A
        if gk_valid
            [zg, Rg] = process_sensor_pixels(KalmanInput(k), 'gk2a', ...
                share_gk2a, variance_base, DtcMIR(k), dtThr(flagDay), ...
                params.kFire, params.trimPerc);
            z_meas = [z_meas zg]; R_meas = [R_meas Rg];
        end

        % S7
        if s7_valid
            [zs, Rs] = process_sensor_pixels(KalmanInput(k), 's7', ...
                share_s7, variance_base, DtcMIR(k), dtThr(flagDay), ...
                params.kFire, params.trimPerc);
            z_meas = [z_meas zs]; R_meas = [R_meas Rs];
        end

        z_all{k} = z_meas;
        R_all{k} = R_meas;
    end
end

function [z_out, R_out] = process_sensor_pixels(rec, sensorType, sensorShare, ...
        var_base, dtcVal, dtThresh, kFire, trimPerc)
    z_out = []; R_out = [];

    if strcmp(sensorType, 'gk2a')
        vec = rec.Gk2aMIR(~isnan(rec.Gk2aMIR));
        indices = find(~isnan(rec.Gk2aMIR));
        lambda = 3.83; temporalW = 1;
        getLat = @(idx) rec.GK2ALat(idx); getLon = @(idx) rec.GK2ALong(idx);
    else
        vec = rec.SentMIR_S7(~isnan(rec.SentMIR_S7));
        indices = find(~isnan(rec.SentMIR_S7));
        lambda = 3.74;
        getLat = @(idx) rec.SentLatS7(idx); getLon = @(idx) rec.SentLongS7(idx);
        if ~isnat(rec.SentTimeOri_S7)
            temporalW = datafusionfunction_time2weight(rec.SentTimeOri_S7 - rec.Time);
        else
            temporalW = 1;
        end
    end
    if isempty(vec), return; end

    if numel(vec) > 2
        [sortedVec, sortIdx] = sort(vec);
        drop = floor(trimPerc * numel(vec));
        keepIdx = (1+drop):(numel(vec)-drop);
        vec = sortedVec(keepIdx);
        indices = indices(sortIdx(keepIdx));
    end

    raw_w = zeros(size(vec));
    for i = 1:numel(vec)
        spectralW = datafusionfunction_spectral2weight(lambda, 0.22);
        dist_km = deg2km(distance(rec.HimLat, rec.HimLong, getLat(indices(i)), getLon(indices(i))));
        raw_w(i) = spectralW * temporalW * datafusionfunction_distance2weight(dist_km/1.4142);
    end
    sw = sum(raw_w);
    if sw > 0, fw = (raw_w/sw)*sensorShare; else, fw = repmat(sensorShare/numel(vec),size(vec)); end

    for i = 1:numel(vec)
        if vec(i) <= dtcVal + dtThresh && abs(vec(i)-dtcVal) <= kFire*sqrt(var_base/fw(i))
            z_out(end+1) = vec(i);
            R_out(end+1) = var_base / fw(i);
        end
    end
end

function x0 = pickInitialValue(rec)
    if ~isnan(rec.HimMIR), x0 = rec.HimMIR;
    elseif ~isempty(rec.Gk2aMIR) && any(~isnan(rec.Gk2aMIR))
        x0 = rec.Gk2aMIR(find(~isnan(rec.Gk2aMIR),1));
    elseif ~isempty(rec.SentMIR_S7) && any(~isnan(rec.SentMIR_S7))
        x0 = rec.SentMIR_S7(find(~isnan(rec.SentMIR_S7),1));
    else, x0 = 300;
    end
end
