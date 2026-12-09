function DTCMIR_new = fillMissingDTC(DTCMIR, DTCDATES)
% FILLMISSINGDTC Fill gaps in a Diurnal Temperature Cycle time series.
%
% Two-pass gap filling:
%   1st pass: For days with all NaN, copy nearest complete day (<=30 days).
%   2nd pass: Remaining NaNs filled with median for that 10-min clock slot.
%
% INPUT:
%   DTCMIR   - 1xN double (10-min resolution, may have NaN gaps)
%   DTCDATES - 1xN datetime (matching timestamps)
%
% OUTPUT:
%   DTCMIR_new - 1xN double (gaps filled)

startDay = dateshift(min(DTCDATES),'start','day');
endDay   = dateshift(max(DTCDATES),'end','day');
fullTime = (startDay : minutes(10) : endDay).';
M = numel(fullTime);
N = numel(DTCMIR);

DTCMIR_filled = NaN(M,1);
[tf,loc] = ismember(DTCDATES(:),fullTime);
DTCMIR_filled(loc(tf)) = DTCMIR(tf);

dayStart = dateshift(fullTime,'start','day');
[uDays,~,idx] = unique(dayStart);
nDays = numel(uDays);
tenMinPerDay = 144;
maxGapDays = 30;

dayIsComplete = accumarray(idx, ~isnan(DTCMIR_filled), ...
    [nDays 1], @(x) all(x) && numel(x)==tenMinPerDay);

% 1st pass: copy nearest complete day
for d = 1:nDays
    idDay = (idx == d);
    if all(isnan(DTCMIR_filled(idDay)))
        distDays = abs(days(uDays - uDays(d)));
        cand = find(dayIsComplete & distDays>0 & distDays<=maxGapDays);
        if ~isempty(cand)
            [~,kk] = min(distDays(cand));
            donorIdx = (idx == cand(kk));
            idIdx = find(idDay);
            donorIdxL = find(donorIdx);
            slotId = mod(idIdx - 1, tenMinPerDay);
            slotDonor = mod(donorIdxL - 1, tenMinPerDay);
            [~, ia, ib] = intersect(slotId, slotDonor);
            if ~isempty(ia)
                DTCMIR_filled(idIdx(ia)) = DTCMIR_filled(donorIdxL(ib));
            end
        end
    end
end

% 2nd pass: median diurnal profile
remSamples = mod(M, tenMinPerDay);
validSeries = DTCMIR_filled;
if remSamples ~= 0
    validSeries = validSeries(1:end-remSamples);
end
dailyMatrix = reshape(validSeries, tenMinPerDay, []);
medianDTC = median(dailyMatrix, 2, 'omitnan');

for s = 1:tenMinPerDay
    slotIdx = s:tenMinPerDay:M;
    nanHere = isnan(DTCMIR_filled(slotIdx));
    if any(nanHere)
        DTCMIR_filled(slotIdx(nanHere)) = medianDTC(s);
    end
end

% Map back to original ordering
DTCMIR_new = NaN(N,1);
[tf2, loc2] = ismember(fullTime, DTCDATES(:));
tf3 = tf2 & loc2 > 0;
DTCMIR_new(loc2(tf3)) = DTCMIR_filled(tf3);

stillNaN = isnan(DTCMIR_new);
if any(stillNaN)
    DTCMIR_new(stillNaN) = median(DTCMIR_new, 'omitnan');
end

DTCMIR_new = DTCMIR_new.';
end
