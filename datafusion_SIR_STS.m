function xPF = datafusion_SIR_STS(KalmanInput, params)
% DATAFUSION_SIR_STS Sequential Importance Resampling particle filter with STS weighting.
%
% Represents the state distribution with weighted particles, using the DTC
% ratio model for propagation and STS-weighted observations for updates.
%
% INPUT:
%   KalmanInput - 1xN struct array (from load_site_data)
%   params      - Struct with fields:
%       variance_base, processNoiseStd, Np, weightCaps [him gk2a s7],
%       kFire, deltaT_day, deltaT_night, epsConsensus, trimPerc
%
% OUTPUT:
%   xPF - Nx1 background temperature estimate (K)

Np = params.Np;
processNoiseStd = params.processNoiseStd;
variance_base   = params.variance_base;

DtcMIR = fillMissingDTC([KalmanInput.DtcMIR], [KalmanInput.Time]);
epochs = numel(KalmanInput);

T_ratio = ones(epochs, 1);
for k = 2:epochs
    if DtcMIR(k-1) ~= 0
        T_ratio(k) = DtcMIR(k) / DtcMIR(k-1);
    end
end

% Build measurements
[z_all, R_all] = build_measurements(KalmanInput, DtcMIR, epochs, params);

% Initialise particles
x0 = pickInitialValue(KalmanInput(1));
particles = x0 + randn(Np, 1);
weights = (1/Np) * ones(Np, 1);

xPF = zeros(epochs, 1);

for k = 1:epochs
    % Propagate
    particles = T_ratio(k) * particles + processNoiseStd * randn(Np, 1);

    % Update weights
    z_k = z_all{k};
    R_k = R_all{k};
    if ~isempty(z_k)
        for i = 1:Np
            like = 1.0;
            for m = 1:numel(z_k)
                diff = z_k(m) - particles(i);
                like = like * exp(-0.5 * diff^2 / R_k(m));
            end
            weights(i) = weights(i) * like;
        end
    end

    wSum = sum(weights);
    if wSum == 0
        weights = (1/Np) * ones(Np, 1);
    else
        weights = weights / wSum;
    end

    % Resample
    particles = resample_systematic(particles, weights);
    weights = (1/Np) * ones(Np, 1);

    xPF(k) = mean(particles);
end
end

%% Systematic resampling
function newParticles = resample_systematic(oldParticles, weights)
    Np = numel(oldParticles);
    cdf = cumsum(weights);
    newParticles = zeros(size(oldParticles));
    step = 1/Np;
    r = rand * step;
    idx = 1;
    for j = 1:Np
        thresh = r + (j-1) * step;
        while thresh > cdf(idx)
            idx = idx + 1;
            if idx > Np, idx = Np; break; end
        end
        newParticles(j) = oldParticles(idx);
    end
end

%% Build measurements with STS weighting (same as 4D-Var)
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
            repGK = NaN; gk_valid_pre = false;
        end
        repS7 = mean(KalmanInput(k).SentMIR_S7, 'omitnan');
        reps = [repHim repGK repS7];
        medRep = median(reps, 'omitnan');

        him_valid = ~isnan(repHim) && abs(repHim-medRep) <= params.epsConsensus;
        gk_valid  = gk_valid_pre && abs(repGK-medRep) <= params.epsConsensus;
        s7_valid  = ~isnan(repS7) && abs(repS7-medRep) <= params.epsConsensus;

        totalCap = cap_him*him_valid + cap_gk2a*gk_valid + cap_s7*s7_valid;
        if totalCap == 0, z_all{k} = []; R_all{k} = []; continue; end

        share_him  = cap_him * him_valid / totalCap;
        share_gk2a = cap_gk2a * gk_valid / totalCap;
        share_s7   = cap_s7 * s7_valid / totalCap;
        z_meas = []; R_meas = [];

        if him_valid
            if repHim <= DtcMIR(k) + dtThr(flagDay)
                fw = share_him;
                if abs(repHim-DtcMIR(k)) <= params.kFire * sqrt(variance_base/fw)
                    z_meas(end+1) = repHim;
                    R_meas(end+1) = variance_base / fw;
                end
            end
        end

        if gk_valid
            [zg, Rg] = process_sensor_pixels(KalmanInput(k), 'gk2a', ...
                share_gk2a, variance_base, DtcMIR(k), dtThr(flagDay), ...
                params.kFire, params.trimPerc);
            z_meas = [z_meas zg]; R_meas = [R_meas Rg];
        end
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
