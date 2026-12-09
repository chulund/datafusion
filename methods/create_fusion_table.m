function FT = create_fusion_table(KI, verbose)
%% create_fusion_table - Convert KalmanInput struct array to FusionTable
%
% This function converts a struct array into fixed-size matrices with
% NaN-padding for variable-length data, and pre-computes STS weights.
%
% Input:
%   KI      - KalmanInput struct array (1xN)
%   verbose - (optional) Print timing info (default: true)
%
% Output:
%   FT      - Struct containing fixed-size arrays and pre-computed weights

if nargin < 2, verbose = true; end
totalTic = tic;

if isempty(KI)
    FT = [];
    return;
end

N = numel(KI);
FT.N = N;

%% ========== STEP 1: Extract Scalar Fields ==========
if verbose, fprintf('[FT] Step 1: Extracting scalar fields...'); stepTic = tic; end

FT.Time = [KI.Time]';
FT.HimMIR = [KI.HimMIR]';
FT.HimRAW = [KI.HimRAW]';  % Unfiltered MIR for fire detection (not cloud-masked)
FT.HimFMA = [KI.HimFMA]';
FT.HimLat = [KI.HimLat]';
FT.HimLong = [KI.HimLong]';

% Cloud mask (may have NaNs)
try
    FT.HimCMA = [KI.HimCMA]';
catch
    FT.HimCMA = nan(N, 1);
end

% DTC with gaps filled
raw_dtc = [KI.DtcMIR];
raw_time = [KI.Time];
FT.DtcMIR = fillMissingDTC(raw_dtc, raw_time)';

if verbose, fprintf(' %.3fs\n', toc(stepTic)); end

%% ========== STEP 1b: MIR Temperature Validity Filter ==========
% Filter out MIR values outside 260-350 K range to exclude:
% - Values < 260 K: undetected clouds or invalid readings
% - Values > 350 K: fire-contaminated pixels
if verbose, fprintf('[FT] Step 1b: Applying MIR temperature filter (260-350 K)...'); stepTic = tic; end % FILTER ENABLED TO MATCH TUNING CONDITIONS

MIR_MIN = 260;  % Kelvin
MIR_MAX = 350;  % Kelvin
APPLY_MIR_FILTER = true;  % Set to true to enable filtering (matches tuning)

% Count filtered values for logging
nHimBefore = sum(~isnan(FT.HimMIR));

% Apply to Himawari
invalid_him = (FT.HimMIR < MIR_MIN) | (FT.HimMIR > MIR_MAX);
FT.HimMIR(invalid_him) = NaN;

nHimFiltered = sum(invalid_him);
if verbose, fprintf(' %.3fs (Him: %d filtered, %.1f%%)\n', toc(stepTic), nHimFiltered, 100*nHimFiltered/max(nHimBefore,1)); end

%% ========== STEP 2: Pre-compute DTC Ratio ==========
if verbose, fprintf('[FT] Step 2: Pre-computing DTC ratio...'); stepTic = tic; end

FT.DtcRatio = ones(N, 1);
FT.DtcRatio(2:end) = FT.DtcMIR(2:end) ./ FT.DtcMIR(1:end-1);
FT.DtcRatio(isnan(FT.DtcRatio) | isinf(FT.DtcRatio)) = 1;
FT.T_ratio = FT.DtcRatio;  % Alias for EnKF/SIR/4DVar compatibility

if verbose, fprintf(' %.3fs\n', toc(stepTic)); end

%% ========== STEP 3: Pre-compute Day/Night Mask ==========
% isDay selects between deltaT_day and deltaT_night: 06-18 h of the time stamp (UTC)
if verbose, fprintf('[FT] Step 3: Pre-computing day/night mask...'); stepTic = tic; end

if isdatetime(FT.Time)
    h = hour(FT.Time);
else
    % Assume datenum
    h = floor(mod(FT.Time, 1) * 24);
end
FT.isDay = (h >= 6) & (h < 18);

if verbose, fprintf(' %.3fs\n', toc(stepTic)); end

%% ========== STEP 4: Pad GK2A Data ==========
if verbose, fprintf('[FT] Step 4: Padding GK2A data...'); stepTic = tic; end

% Determine max pixels
gk2a_sizes = cellfun(@numel, {KI.Gk2aMIR});
P = max(gk2a_sizes);
if isempty(P) || P == 0, P = 1; end

FT.Gk2aMIR = nan(N, P);
FT.Gk2aLat = nan(N, P);
FT.Gk2aLong = nan(N, P);

for k = 1:N
    vals = KI(k).Gk2aMIR;
    if ~isempty(vals)
        n = numel(vals);
        FT.Gk2aMIR(k, 1:n) = vals(:)';
        if isfield(KI, 'GK2ALat') && ~isempty(KI(k).GK2ALat)
            FT.Gk2aLat(k, 1:n) = KI(k).GK2ALat(:)';
            FT.Gk2aLong(k, 1:n) = KI(k).GK2ALong(:)';
        end
    end
end

% Apply MIR temperature filter to GK2A (before computing validity mask)
nGk2aBefore = sum(~isnan(FT.Gk2aMIR), 'all');
invalid_gk2a = (FT.Gk2aMIR < MIR_MIN) | (FT.Gk2aMIR > MIR_MAX);
FT.Gk2aMIR(invalid_gk2a) = NaN;
nGk2aFiltered = sum(invalid_gk2a, 'all');
if verbose, fprintf('     GK2A: %d filtered (%.1f%%)\n', nGk2aFiltered, 100*nGk2aFiltered/max(nGk2aBefore,1)); end

FT.Gk2aValid = ~isnan(FT.Gk2aMIR);
FT.P = P;

if verbose, fprintf(' %.3fs (P=%d)\n', toc(stepTic), P); end

%% ========== STEP 5: Pad S7 Data ==========
if verbose, fprintf('[FT] Step 5: Padding S7 data...'); stepTic = tic; end

s7_sizes = cellfun(@numel, {KI.SentMIR_S7});
Q = max(s7_sizes);
if isempty(Q) || Q == 0, Q = 1; end

FT.S7MIR = nan(N, Q);
FT.S7Lat = nan(N, Q);
FT.S7Long = nan(N, Q);
FT.S7TimeDiff = nan(N, 1);

for k = 1:N
    vals = KI(k).SentMIR_S7;
    if ~isempty(vals)
        n = numel(vals);
        FT.S7MIR(k, 1:n) = vals(:)';
        if isfield(KI, 'SentLatS7') && ~isempty(KI(k).SentLatS7)
            FT.S7Lat(k, 1:n) = KI(k).SentLatS7(:)';
            FT.S7Long(k, 1:n) = KI(k).SentLongS7(:)';
        end
    end
end
% Time difference in minutes (SLSTR acquisition minus AHI epoch)
if isfield(KI, 'SentTimeOri_S7')
    FT.S7TimeDiff = minutes([KI.SentTimeOri_S7]' - FT.Time);
end

% Apply MIR temperature filter to S7 (before computing validity mask)
nS7Before = sum(~isnan(FT.S7MIR), 'all');
invalid_s7 = (FT.S7MIR < MIR_MIN) | (FT.S7MIR > MIR_MAX);
FT.S7MIR(invalid_s7) = NaN;
nS7Filtered = sum(invalid_s7, 'all');
if verbose, fprintf('     S7: %d filtered (%.1f%%)\n', nS7Filtered, 100*nS7Filtered/max(nS7Before,1)); end

FT.S7Valid = ~isnan(FT.S7MIR);
FT.Q = Q;

if verbose, fprintf(' %.3fs (Q=%d)\n', toc(stepTic), Q); end

%% ========== STEP 6: Pre-compute STS Weights ==========
if verbose, fprintf('[FT] Step 6: Pre-computing STS weights...'); stepTic = tic; end

% --- Spectral Weights (CONSTANTS) ---
% Gaussian in the distance from the Himawari-9 AHI band 7 centre (3.8289 um).
% The methods normalise the weights within each sensor to the sensor's share
% (weight caps), so this constant and the per-epoch SLSTR temporal weight
% cancel; the distance weights divide the share among the matched pixels.
FT.W_spectral_him = datafusionfunction_spectral2weight(3.8289, 0.22);
FT.W_spectral_gk2a = datafusionfunction_spectral2weight(3.83, 0.22);
FT.W_spectral_s7 = datafusionfunction_spectral2weight(3.74, 0.22);

% --- Temporal Weights for S7 ---
% S7 is not coincident; weight based on time difference
FT.W_temporal_s7 = ones(N, 1);
validTimeDiff = ~isnan(FT.S7TimeDiff);
if any(validTimeDiff)
    FT.W_temporal_s7(validTimeDiff) = arrayfun(@(x) datafusionfunction_time2weight(x), FT.S7TimeDiff(validTimeDiff));
end

% --- Distance Weights for GK2A ---
FT.W_distance_gk2a = distance_weights(FT, FT.Gk2aLat, FT.Gk2aLong, FT.Gk2aValid);

% --- Distance Weights for S7 ---
FT.W_distance_s7 = distance_weights(FT, FT.S7Lat, FT.S7Long, FT.S7Valid);

if verbose, fprintf(' %.3fs\n', toc(stepTic)); end

%% ========== STEP 7: Pre-compute Raw Weights ==========
if verbose, fprintf('[FT] Step 7: Pre-computing raw STS weights...'); stepTic = tic; end

% Raw weight = spectral * temporal * distance
% Himawari: temporal=1, distance=0 (center pixel)
FT.W_raw_him = FT.W_spectral_him * 1 * 1; % Scalar

% GK2A: temporal=1 (coincident), distance varies
FT.W_raw_gk2a = FT.W_spectral_gk2a * 1 * FT.W_distance_gk2a;

% S7: temporal varies, distance varies
FT.W_raw_s7 = FT.W_spectral_s7 * (FT.W_temporal_s7 .* FT.W_distance_s7);

if verbose, fprintf(' %.3fs\n', toc(stepTic)); end

%% ========== DONE ==========
if verbose
    fprintf('[FT] Total conversion time: %.3fs\n', toc(totalTic));
    fprintf('[FT] Table size: N=%d, P=%d (GK2A), Q=%d (S7)\n', N, P, Q);
end

end

function W = distance_weights(FT, lat, lon, valid)
% Weight of each matched pixel from its great-circle distance to the AHI pixel
% (distance divided by 1.4142 km)
[r, ~] = find(valid);
W = nan(size(valid));
dist_km = deg2km(distance(FT.HimLat(r), FT.HimLong(r), lat(valid), lon(valid)));
W(valid) = datafusionfunction_distance2weight(dist_km / 1.4142);
end
