function KalmanInput = load_site_data(siteDir)
% LOAD_SITE_DATA Load CSV data files for a site into KalmanInput struct.
%
% INPUT:
%   siteDir  - Path to a site directory containing:
%              himawari9_B7_XXXX.csv, dtc_XXXX.csv,
%              gk2a_AMI_XXXX.csv, sentinel3_S7_XXXX.csv
%
% OUTPUT:
%   KalmanInput - 1xN struct array with fields:
%       Time, HimMIR, HimRAW, HimFMA, HimCMA, HimLat, HimLong,
%       DtcMIR, Gk2aMIR, GK2ALat, GK2ALong,
%       SentMIR_S7, SentLatS7, SentLongS7, SentTimeOri_S7

    % Find CSV files in the directory
    himFile = dir(fullfile(siteDir, 'himawari9_B7_*.csv'));
    dtcFile = dir(fullfile(siteDir, 'dtc_*.csv'));
    gk2aFile = dir(fullfile(siteDir, 'gk2a_AMI_*.csv'));
    s7File  = dir(fullfile(siteDir, 'sentinel3_S7_*.csv'));

    if isempty(himFile)
        error('load_site_data: No himawari9_B7_*.csv found in %s', siteDir);
    end

    %% 1. Himawari-9 AHI
    him = readtable(fullfile(siteDir, himFile(1).name));
    him.Time = datetime(him.Time, 'InputFormat', 'yyyy-MM-dd HH:mm:ss');
    N = height(him);

    %% 2. DTC
    dtc = readtable(fullfile(siteDir, dtcFile(1).name));

    %% 3. GK2A AMI
    if ~isempty(gk2aFile)
        gk2a = readtable(fullfile(siteDir, gk2aFile(1).name));
        gk2a.Time = datetime(gk2a.Time, 'InputFormat', 'yyyy-MM-dd HH:mm:ss');
        % Determine number of GK2A pixels
        mirCols = contains(gk2a.Properties.VariableNames, 'MIR_px');
        P = sum(mirCols) ;
    else
        gk2a = [];
        P = 0;
    end

    %% 4. Sentinel-3 SLSTR S7
    if ~isempty(s7File)
        s7 = readtable(fullfile(siteDir, s7File(1).name));
        s7.Time = datetime(s7.Time, 'InputFormat', 'yyyy-MM-dd HH:mm:ss');
        mirCols = contains(s7.Properties.VariableNames, 'MIR_px');
        Q = sum(mirCols);
    else
        s7 = [];
        Q = 0;
    end

    %% 5. Build KalmanInput struct array
    KalmanInput = struct();
    for k = 1:N
        KalmanInput(k).Time = him.Time(k);
        KalmanInput(k).HimMIR = him.HimMIR(k);
        KalmanInput(k).HimRAW = him.HimRAW(k);
        KalmanInput(k).HimFMA = him.HimFMA(k);

        if ismember('HimCMA', him.Properties.VariableNames)
            KalmanInput(k).HimCMA = him.HimCMA(k);
        else
            KalmanInput(k).HimCMA = NaN;
        end

        KalmanInput(k).HimLat = him.HimLat(k);
        KalmanInput(k).HimLong = him.HimLong(k);

        % DTC
        KalmanInput(k).DtcMIR = dtc.DtcMIR_filled(k);

        % GK2A
        if P > 0
            mirVals = nan(1, P);
            latVals = nan(1, P);
            lonVals = nan(1, P);
            for p = 1:P
                mirVals(p) = gk2a.(sprintf('MIR_px%d', p))(k);
                latVals(p) = gk2a.(sprintf('Lat_px%d', p))(k);
                lonVals(p) = gk2a.(sprintf('Long_px%d', p))(k);
            end
            KalmanInput(k).Gk2aMIR = mirVals;
            KalmanInput(k).GK2ALat = latVals;
            KalmanInput(k).GK2ALong = lonVals;
        else
            KalmanInput(k).Gk2aMIR = [];
            KalmanInput(k).GK2ALat = [];
            KalmanInput(k).GK2ALong = [];
        end

        % Sentinel-3 S7
        if Q > 0
            mirVals = nan(1, Q);
            latVals = nan(1, Q);
            lonVals = nan(1, Q);
            for q = 1:Q
                mirVals(q) = s7.(sprintf('MIR_px%d', q))(k);
                latVals(q) = s7.(sprintf('Lat_px%d', q))(k);
                lonVals(q) = s7.(sprintf('Long_px%d', q))(k);
            end
            KalmanInput(k).SentMIR_S7 = mirVals;
            KalmanInput(k).SentLatS7  = latVals;
            KalmanInput(k).SentLongS7 = lonVals;

            % Reconstruct SentTimeOri_S7 from TimeDiff_min
            if ismember('TimeDiff_min', s7.Properties.VariableNames) && ~isnan(s7.TimeDiff_min(k))
                KalmanInput(k).SentTimeOri_S7 = him.Time(k) + minutes(s7.TimeDiff_min(k));
            else
                KalmanInput(k).SentTimeOri_S7 = NaT;
            end
        else
            KalmanInput(k).SentMIR_S7 = [];
            KalmanInput(k).SentLatS7  = [];
            KalmanInput(k).SentLongS7 = [];
            KalmanInput(k).SentTimeOri_S7 = NaT;
        end
    end

    fprintf('Loaded site data: %d epochs, %d GK2A pixels, %d S7 pixels\n', N, P, Q);
end
