%% run_fusion.m — Unified runner for multi-sensor data fusion
% =========================================================================
% Interactive script to run any of the four data-assimilation methods
% (KF, EnKF, 4D-Var, SIR) on a chosen site with configurable parameters.
%
% Usage:
%   1. Run this script: >> run_fusion
%   2. Follow the prompts to select site, method, parameters, etc.
%
% Alternatively, set variables before running to skip prompts:
%   cfg.siteDir    = 'data/example_site_0618';
%   cfg.method     = 'KF';
%   cfg.useOptimal = true;
%   cfg.fixedSeed  = 42;
%   cfg.plotFigures = true;
%   cfg.outputDir  = 'output';
%   run_fusion
% =========================================================================

%% Setup
scriptDir = fileparts(mfilename('fullpath'));
if isempty(scriptDir), scriptDir = pwd; end
addpath(scriptDir);

fprintf('\n');
fprintf('============================================================\n');
fprintf('  Multi-Sensor Data Fusion for Wildfire Detection\n');
fprintf('  Trihantoro, Reinke & Jones (2026)\n');
fprintf('============================================================\n\n');

%% 1. Select site
if ~exist('cfg', 'var'), cfg = struct(); end

if ~isfield(cfg, 'siteDir') || isempty(cfg.siteDir)
    % List available example sites
    dataDirs = dir(fullfile(scriptDir, 'data', 'example_site_*'));
    if isempty(dataDirs)
        error('No example site data found in data/. See README for data setup.');
    end
    fprintf('Available sites:\n');
    for i = 1:numel(dataDirs)
        fprintf('  [%d] %s\n', i, dataDirs(i).name);
    end
    fprintf('  [0] Custom path\n');
    choice = input('Select site number: ');
    if choice == 0
        cfg.siteDir = input('Enter path to site directory: ', 's');
    else
        cfg.siteDir = fullfile(scriptDir, 'data', dataDirs(choice).name);
    end
end

fprintf('Loading data from: %s\n', cfg.siteDir);
KalmanInput = load_site_data(cfg.siteDir);

%% 2. Select method
if ~isfield(cfg, 'method') || isempty(cfg.method)
    fprintf('\nData assimilation methods:\n');
    fprintf('  [1] KF    — Standard Kalman Filter (recommended)\n');
    fprintf('  [2] EnKF  — Ensemble Kalman Filter\n');
    fprintf('  [3] 4DVar — Weak-constraint 4D-Var\n');
    fprintf('  [4] SIR   — Sequential Importance Resampling\n');
    fprintf('  [5] DTC   — DTC baseline only (no assimilation)\n');
    choice = input('Select method [1]: ');
    if isempty(choice), choice = 1; end
    methods = {'KF', 'EnKF', '4DVar', 'SIR', 'DTC'};
    cfg.method = methods{choice};
end
fprintf('Method: %s\n', cfg.method);

%% 3. Use optimised parameters or custom?
if ~isfield(cfg, 'useOptimal')
    fprintf('\nParameter options:\n');
    fprintf('  [1] Use paper-optimised parameters\n');
    fprintf('  [2] Enter custom parameters\n');
    choice = input('Select [1]: ');
    if isempty(choice), choice = 1; end
    cfg.useOptimal = (choice == 1);
end

if cfg.useOptimal
    params = load_optimised_params(scriptDir);
    fprintf('Loaded optimised parameters from data/optimised_parameters.csv\n');
else
    params = get_custom_params(cfg.method);
end

%% 4. Fixed seed for reproducibility?
if ~isfield(cfg, 'fixedSeed')
    if any(strcmpi(cfg.method, {'EnKF', 'SIR'}))
        fprintf('\nUse fixed random seed for reproducibility? (Monte Carlo methods)\n');
        choice = input('Enter seed number (or 0 for random) [42]: ');
        if isempty(choice), choice = 42; end
        cfg.fixedSeed = choice;
    else
        cfg.fixedSeed = 0;
    end
end

if cfg.fixedSeed > 0
    rng(cfg.fixedSeed);
    fprintf('Random seed set to: %d\n', cfg.fixedSeed);
end

%% 5. Plot figures?
if ~isfield(cfg, 'plotFigures')
    choice = input('\nPlot figures? (y/n) [y]: ', 's');
    if isempty(choice), choice = 'y'; end
    cfg.plotFigures = strcmpi(choice, 'y');
end

%% 6. Output directory
if ~isfield(cfg, 'outputDir') || isempty(cfg.outputDir)
    choice = input('Output directory [output]: ', 's');
    if isempty(choice), choice = 'output'; end
    cfg.outputDir = fullfile(scriptDir, choice);
end
if ~exist(cfg.outputDir, 'dir'), mkdir(cfg.outputDir); end

%% ================ RUN FUSION ================
fprintf('\n--- Running %s ---\n', cfg.method);
tic;

switch upper(cfg.method)
    case 'KF'
        bgTemp = datafusion_KF_STS(KalmanInput, params);

    case 'ENKF'
        bgTemp = datafusion_EnKF_STS(KalmanInput, params);

    case '4DVAR'
        bgTemp = datafusion_4DVar_STS(KalmanInput, params);

    case 'SIR'
        bgTemp = datafusion_SIR_STS(KalmanInput, params);

    case 'DTC'
        % DTC-only baseline (no assimilation)
        bgTemp = fillMissingDTC([KalmanInput.DtcMIR], [KalmanInput.Time])';

    otherwise
        error('Unknown method: %s', cfg.method);
end

elapsed = toc;
fprintf('Completed in %.1f seconds (%d epochs)\n', elapsed, numel(bgTemp));

%% ================ FIRE DETECTION ================
fprintf('\n--- Fire Detection ---\n');
himRAW = [KalmanInput.HimRAW]';
fireThreshold = params.thFire;
residual = himRAW - bgTemp;
fireMask = residual >= fireThreshold;
nFire = sum(fireMask & ~isnan(residual));
fprintf('Fire threshold: %.1f K\n', fireThreshold);
fprintf('Fire detections: %d\n', nFire);

%% ================ COMPUTE RMSE ================
himMIR = [KalmanInput.HimMIR]';
validMask = ~isnan(himMIR) & ~isnan(bgTemp) & himMIR >= 260 & himMIR <= 350;
rmse = sqrt(mean((bgTemp(validMask) - himMIR(validMask)).^2));
fprintf('Background RMSE vs AHI: %.2f K (%d valid obs)\n', rmse, sum(validMask));

%% ================ SAVE OUTPUT ================
Time = [KalmanInput.Time]';
outTable = table(Time, bgTemp, himRAW, himMIR, residual, fireMask);
outFile = fullfile(cfg.outputDir, sprintf('fusion_output_%s.csv', cfg.method));
% Convert datetime to string for CSV
outTable.Time = string(outTable.Time, 'yyyy-MM-dd HH:mm:ss');
writetable(outTable, outFile);
fprintf('\nResults saved to: %s\n', outFile);

%% ================ PLOT ================
if cfg.plotFigures
    fprintf('\n--- Generating Figures ---\n');

    Time = [KalmanInput.Time]';
    DtcMIR = fillMissingDTC([KalmanInput.DtcMIR], [KalmanInput.Time])';

    % Figure 1: Background temperature time series
    fig1 = figure('Position', [100 100 1200 500]);
    plot(Time, himRAW, '.', 'Color', [0.7 0.7 0.7], 'MarkerSize', 1); hold on;
    plot(Time, DtcMIR, 'b-', 'LineWidth', 0.5);
    plot(Time, bgTemp, 'r-', 'LineWidth', 1.2);
    if nFire > 0
        plot(Time(fireMask & ~isnan(residual)), himRAW(fireMask & ~isnan(residual)), ...
             'r^', 'MarkerSize', 6, 'MarkerFaceColor', 'r');
    end
    legend('HimRAW', 'DTC', sprintf('%s Background', cfg.method), 'Fire Detection', ...
           'Location', 'best');
    xlabel('Time'); ylabel('Brightness Temperature (K)');
    title(sprintf('%s — Background Temperature & Fire Detections', cfg.method));
    grid on;
    saveas(fig1, fullfile(cfg.outputDir, sprintf('timeseries_%s.png', cfg.method)));

    % Figure 2: Residual (observation - background)
    fig2 = figure('Position', [100 100 1200 400]);
    plot(Time, residual, '.', 'Color', [0.5 0.5 0.5], 'MarkerSize', 1); hold on;
    yline(fireThreshold, 'r--', 'LineWidth', 1.5);
    yline(-fireThreshold, 'b--', 'LineWidth', 1.5);
    xlabel('Time'); ylabel('Residual (K)');
    title(sprintf('%s — Observation Minus Background Residual', cfg.method));
    legend('Residual', sprintf('+%.0f K threshold', fireThreshold), ...
           sprintf('-%.0f K', fireThreshold));
    grid on;
    saveas(fig2, fullfile(cfg.outputDir, sprintf('residual_%s.png', cfg.method)));

    fprintf('Figures saved to: %s\n', cfg.outputDir);
end

fprintf('\n============================================================\n');
fprintf('  Run complete. Method: %s | RMSE: %.2f K | Fires: %d\n', ...
    cfg.method, rmse, nFire);
fprintf('============================================================\n');

%% ===================== HELPER FUNCTIONS ================================

function params = load_optimised_params(scriptDir)
    % Load canonical parameters from CSV
    csvFile = fullfile(scriptDir, 'data', 'optimised_parameters.csv');
    T = readtable(csvFile, 'TextType', 'string');

    params = struct();
    for i = 1:height(T)
        name = char(T.Parameter(i));
        val = T.Value(i);
        switch name
            case 'variance_base',       params.variance_base = val;
            case 'process_noise',        params.Qww = val;
                                         params.Q_process = val;
                                         params.Q_base = val;
            case 'fire_threshold',       params.thFire = val;
            case 'innovation_gain',      params.kFire = val;
            case 'consensus_threshold',  params.epsConsensus = val;
            case 'trim_percentage',      params.trimPerc = val;
            case 'deltaT_day',           params.deltaT_day = val;
            case 'deltaT_night',         params.deltaT_night = val;
            case 'weight_cap_him',       w_him = val;
            case 'weight_cap_gk2a',      w_gk2a = val;
            case 'weight_cap_s7',        w_s7 = val;
            case 'H_sys',               params.H_sys = val;
            case 'noise_scale',          params.noiseScale = val;
            case 'cov_inflation',        params.covInfl = val;
            case 'ensemble_size',        params.N_ens = val;
            case 'step_size',            params.stepSize = val;
            case 'window_length',        params.Nw = val;
            case 'max_iterations',       params.maxIters = val;
            case 'particle_count',       params.Np = val;
            case 'process_noise_std',    params.processNoiseStd = val;
        end
    end
    params.weightCaps = [w_him w_gk2a w_s7];
end

function params = get_custom_params(method)
    % Interactive parameter entry
    fprintf('\n--- Custom Parameters ---\n');
    fprintf('Press Enter to accept default values shown in brackets.\n\n');

    params.variance_base = prompt_param('Observation variance (K^2)', 152.17);
    params.Qww           = prompt_param('Process noise Q (K^2)', 0.015);
    params.Q_process     = params.Qww;
    params.Q_base        = params.Qww;
    params.thFire        = prompt_param('Fire threshold (K)', 25.0);
    params.kFire         = prompt_param('Innovation gain k_fire', 13.1);
    params.epsConsensus  = prompt_param('Consensus threshold (K)', 28.7);
    params.trimPerc      = prompt_param('Trim percentage', 0.28);
    params.deltaT_day    = prompt_param('Delta-T day limit (K)', 89.0);
    params.deltaT_night  = prompt_param('Delta-T night limit (K)', 50.52);

    w_him  = prompt_param('Weight cap Himawari', 0.25);
    w_gk2a = prompt_param('Weight cap GK2A', 0.25);
    w_s7   = prompt_param('Weight cap S7', 0.50);
    params.weightCaps = [w_him w_gk2a w_s7];

    switch upper(method)
        case 'KF'
            params.H_sys = prompt_param('H_sys (system noise mapping)', 0.4);
        case 'ENKF'
            params.N_ens     = prompt_param('Ensemble size', 51);
            params.noiseScale = prompt_param('Noise scale', 1.4);
            params.covInfl    = prompt_param('Covariance inflation', 1.5);
            params.H_sys     = 0.4;
        case '4DVAR'
            params.Nw        = prompt_param('Window length (epochs)', 2);
            params.maxIters  = prompt_param('Max gradient iterations', 100);
            params.stepSize  = prompt_param('Step size', 0.00018);
            params.H_sys     = 0.4;
        case 'SIR'
            params.Np              = prompt_param('Particle count', 51);
            params.processNoiseStd = prompt_param('Process noise std (K)', 0.1225);
            params.H_sys           = 0.4;
    end
end

function val = prompt_param(name, default)
    s = input(sprintf('  %s [%.6g]: ', name, default), 's');
    if isempty(s)
        val = default;
    else
        val = str2double(s);
    end
end
