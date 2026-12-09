function KalmanInput = load_site_data(siteDir)
% LOAD_SITE_DATA Load the four CSV files of a site into a struct array.
%
% INPUT:
%   siteDir  - Path to a site directory containing:
%              himawari9_B7_XXXX.csv, dtc_XXXX.csv,
%              gk2a_AMI_XXXX.csv, sentinel3_S7_XXXX.csv
%
% OUTPUT:
%   KalmanInput - 1xN struct array with fields:
%       Time (UTC), HimMIR, HimRAW, HimFMA, HimCMA, HimLat, HimLong,
%       DtcMIR, Gk2aMIR, GK2ALat, GK2ALong,
%       SentMIR_S7, SentLatS7, SentLongS7, SentTimeOri_S7

him = read_one(siteDir, 'himawari9_B7_*.csv');
dtc = read_one(siteDir, 'dtc_*.csv');
gk2a = read_one(siteDir, 'gk2a_AMI_*.csv');
s7 = read_one(siteDir, 'sentinel3_S7_*.csv');
N = height(him);

col = @(v) num2cell(v(:)');
rows = @(M) mat2cell(M, ones(N, 1), size(M, 2))';
[gkT, gkLat, gkLon] = pixel_columns(gk2a);
[s7T, s7Lat, s7Lon] = pixel_columns(s7);
s7Time = NaT(N, 1);
hasDiff = ~isnan(s7.TimeDiff_min);
s7Time(hasDiff) = him.Time(hasDiff) + minutes(s7.TimeDiff_min(hasDiff));

KalmanInput = struct('Time', col(him.Time), 'HimMIR', col(him.HimMIR), 'HimRAW', col(him.HimRAW), ...
    'HimFMA', col(him.HimFMA), 'HimCMA', col(him.HimCMA), 'HimLat', col(him.HimLat), ...
    'HimLong', col(him.HimLong), 'DtcMIR', col(dtc.DtcMIR_filled), ...
    'Gk2aMIR', rows(gkT), 'GK2ALat', rows(gkLat), 'GK2ALong', rows(gkLon), ...
    'SentMIR_S7', rows(s7T), 'SentLatS7', rows(s7Lat), 'SentLongS7', rows(s7Lon), ...
    'SentTimeOri_S7', col(s7Time));
fprintf('Loaded %s: %d epochs, %d AMI pixels, %d SLSTR pixels\n', siteDir, N, size(gkT, 2), size(s7T, 2));
end

function T = read_one(siteDir, pattern)
f = dir(fullfile(siteDir, pattern));
if isempty(f), error('load_site_data: no %s in %s', pattern, siteDir); end
T = readtable(fullfile(siteDir, f(1).name));
if ~isdatetime(T.Time), T.Time = datetime(T.Time, 'InputFormat', 'yyyy-MM-dd HH:mm:ss'); end
end

function [bt, lat, lon] = pixel_columns(T)
n = sum(startsWith(T.Properties.VariableNames, 'MIR_px'));
names = @(prefix) compose("%s%d", prefix, 1:n);
bt = T{:, names("MIR_px")};
lat = T{:, names("Lat_px")};
lon = T{:, names("Long_px")};
end
