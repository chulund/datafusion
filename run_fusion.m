%% run_fusion.m - Run one fusion method on one site
%
% Interactive use:
%   >> run_fusion
% Non-interactive use: set cfg first; missing fields are asked for.
%   cfg.siteDir     = 'data/example_site_0618';  % folder with the four input CSV files
%   cfg.method      = 'KF';      % 'KF', 'EnKF', 'SIR', '4DVar' or 'DTC'
%   cfg.seed        = 42;        % random seed (EnKF and SIR)
%   cfg.plotFigures = false;
%   cfg.outputDir   = 'output';
%   cfg.params      = struct();  % optional: values that replace the tuned settings,
%                                % e.g. struct('covInfl', 1.5)
%   run_fusion
%
% The settings are those of the paper: revision_config('revised_labelfree', ...) with the
% tuned values in data/tuning (also listed in data/tuned_parameters.csv).

setup_paths;
if ~exist('cfg', 'var'), cfg = struct(); end

%% Choices
if ~isfield(cfg, 'siteDir') || isempty(cfg.siteDir)
    d = dir(fullfile(repoRoot, 'data', 'example_site_*'));
    for i = 1:numel(d), fprintf('  [%d] %s\n', i, d(i).name); end
    fprintf('  [0] another folder\n');
    c = input('Site [1]: ');
    if isempty(c), c = 1; end
    if c == 0
        cfg.siteDir = input('Site folder: ', 's');
    else
        cfg.siteDir = fullfile(repoRoot, 'data', d(c).name);
    end
end
methodNames = {'KF', 'EnKF', 'SIR', '4DVar', 'DTC'};
if ~isfield(cfg, 'method') || isempty(cfg.method)
    for i = 1:numel(methodNames), fprintf('  [%d] %s\n', i, methodNames{i}); end
    c = input('Method [1]: ');
    if isempty(c), c = 1; end
    cfg.method = methodNames{c};
end
iMethod = find(strcmpi(cfg.method, methodNames), 1);
if isempty(iMethod), error('run_fusion: unknown method %s', cfg.method); end
cfg.method = methodNames{iMethod};
if ~isfield(cfg, 'seed'), cfg.seed = 42; end
if ~isfield(cfg, 'plotFigures'), cfg.plotFigures = true; end
if ~isfield(cfg, 'outputDir') || isempty(cfg.outputDir), cfg.outputDir = fullfile(repoRoot, 'output'); end
if ~isfield(cfg, 'params'), cfg.params = struct(); end
if ~exist(cfg.outputDir, 'dir'), mkdir(cfg.outputDir); end

%% Input data and settings
FT = create_fusion_table(load_site_data(cfg.siteDir), false);
[p, o] = revision_config('revised_labelfree', cfg.method, fullfile(repoRoot, 'data', 'tuning'));
for f = fieldnames(cfg.params)', p.(f{1}) = cfg.params.(f{1}); end
p.Q_process = p.Qww;
p.Q_base = p.Qww;
p.seed = cfg.seed;

%% Background estimate
tRun = tic;
switch cfg.method
    case 'KF',    bgTemp = wrapper_KF(FT, p, true);
    case 'EnKF',  bgTemp = wrapper_EnKF(FT, p, true, o.nEns);
    case 'SIR',   bgTemp = wrapper_SIR(FT, p, true, o.nPart);
    case '4DVar', bgTemp = wrapper_4DVar(FT, p, true);
    case 'DTC'    % DTC forecast without assimilation: every observation is rejected
        q = p;
        q.Qww = 1000; q.H_sys = 0.001; q.kFire = 0; q.epsConsensus = 0;
        bgTemp = wrapper_KF(FT, q, true);
end
bgTemp = bgTemp(:);
elapsed = toc(tRun);

%% Fire detection and fit RMSE (epochs after spin-up, as in the paper)
post = (1:numel(bgTemp))' > o.spinup;
residual = FT.HimRAW - bgTemp;
fireMask = post & residual >= p.thFire;
ok = post & ~isnan(bgTemp) & ~isnan(FT.HimMIR) & FT.HimFMA == 0;
rmseFit = sqrt(mean((bgTemp(ok) - FT.HimMIR(ok)).^2));
[~, siteName] = fileparts(char(cfg.siteDir));
fprintf('%-6s %s: fit RMSE against AHI %.2f K, %d detections at %g K, %.1f s\n', ...
    cfg.method, siteName, rmseFit, sum(fireMask), p.thFire, elapsed);

%% Output
outBase = fullfile(cfg.outputDir, sprintf('%s_%s', siteName, cfg.method));
outTable = table(string(FT.Time, 'yyyy-MM-dd HH:mm:ss'), bgTemp, FT.HimRAW, FT.HimMIR, residual, fireMask, ...
    'VariableNames', {'Time', 'bgTemp', 'himRAW', 'himMIR', 'residual', 'fireMask'});
writetable(outTable, [outBase '.csv']);
if cfg.plotFigures
    fig = figure('Position', [100 100 1200 700]);
    tiledlayout(2, 1, 'TileSpacing', 'compact');
    nexttile;
    plot(FT.Time, FT.HimRAW, '.', 'Color', [0.7 0.7 0.7], 'MarkerSize', 2); hold on;
    plot(FT.Time, bgTemp, '-', 'LineWidth', 1);
    plot(FT.Time(fireMask), FT.HimRAW(fireMask), '^', 'MarkerSize', 5);
    ylabel('Brightness temperature (K)');
    legend('AHI', [cfg.method ' background'], 'Detection', 'Location', 'best');
    nexttile;
    plot(FT.Time, residual, '.', 'Color', [0.5 0.5 0.5], 'MarkerSize', 2);
    yline(p.thFire, '--');
    ylabel('Observed minus background (K)');
    exportgraphics(fig, [outBase '.png'], 'Resolution', 200);
end
