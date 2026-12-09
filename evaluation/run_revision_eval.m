%% run_revision_eval.m - Evaluate methods on the validation sites
%
% The defaults give the main run of the paper. Environment variables change them:
%   DF_CONFIG     configuration (default 'revised_labelfree'; see revision_config.m)
%   DF_METHODS    comma list (default 'KF,EnKF,SIR,4DVar,DTC')
%   DF_SEEDS      seeds for EnKF and SIR (default 10); other methods run once
%   DF_WORKERS    parallel workers (default min(16, physical cores))
%   DF_WITHHELD   fraction of epochs withheld for the separate check (default 0.1)
%   DF_WBLOCK     withheld block length in epochs (default 18 = 3 h)
%   DF_N          ensemble/particle size override (sensitivity runs)
%   DF_NW         4D-Var window override (sensitivity runs)
%   DF_COVINFL    EnKF inflation factor override (sensitivity runs)
%   DF_SAVE_BG    1 stores background series (default 0)
%   DF_TUNED_DIR  folder with tuning_<method>.mat (default data/tuning)
%   DF_TAG        label added to output names (default 'main')
%   DF_SUBSET     use only the first n validation sites (quick tests)
%   DF_AHI_ONLY   1 removes AMI and SLSTR from the method inputs (ablation)
% Outputs (in <DF_OUT_DIR>/eval/): eval_<config>_<tag>_<method>.mat per method,
% summary_<config>_<tag>.csv, manifest_<config>_<tag>.txt.

P = df_paths();
cfgName  = env_or('DF_CONFIG', 'revised_labelfree');
methods  = strsplit(env_or('DF_METHODS', 'KF,EnKF,SIR,4DVar,DTC'), ',');
nSeeds   = str2double(env_or('DF_SEEDS', '10'));
nWorkers = str2double(env_or('DF_WORKERS', num2str(min(16, feature('numcores')))));
wFrac    = str2double(env_or('DF_WITHHELD', '0.1'));
overN    = str2double(env_or('DF_N', 'NaN'));
overNw   = str2double(env_or('DF_NW', 'NaN'));
overInfl = str2double(env_or('DF_COVINFL', 'NaN'));
saveBg   = strcmp(env_or('DF_SAVE_BG', '0'), '1');
tunedDir = env_or('DF_TUNED_DIR', P.tuned);
tag      = env_or('DF_TAG', 'main');
outDir   = fullfile(P.out, 'eval');
if ~exist(outDir, 'dir'), mkdir(outDir); end
diary(fullfile(outDir, sprintf('log_%s_%s.txt', cfgName, tag)));

%% Manifest
[~, gitHash] = system('git rev-parse HEAD');
[~, gitDirty] = system('git status --porcelain');
fid = fopen(fullfile(outDir, sprintf('manifest_%s_%s.txt', cfgName, tag)), 'w');
fprintf(fid, 'started %s\ncommit %s', char(datetime('now')), gitHash);
fprintf(fid, 'uncommitted changes: %d lines\n', numel(splitlines(strtrim(gitDirty))) * ~isempty(strtrim(gitDirty)));
fprintf(fid, 'config %s | methods %s | seeds %d | withheld %.2f | N %g | Nw %g | tunedDir %s\n', ...
    cfgName, strjoin(methods, ','), nSeeds, wFrac, overN, overNw, tunedDir);
fclose(fid);

%% Data
S = load(fullfile(P.matfile, 'site_split.mat'), 'val_site_ids');
siteIds = S.val_site_ids(:);
bdc = build_burn_dates(P.baFile);
ftDir = P.ftDir;
keep = arrayfun(@(s) isfile(fullfile(ftDir, sprintf('site_%04d.mat', s))), siteIds);
siteIds = siteIds(keep);
if ~all(keep)
    warning('Only %d of %d validation sites have a site file in %s; the paper used all of them.', ...
        sum(keep), numel(keep), ftDir);
end
subsetN = str2double(env_or('DF_SUBSET', 'Inf'));
if isfinite(subsetN), siteIds = siteIds(1:subsetN); end
nSites = numel(siteIds);
fprintf('%d validation sites, %d burned (site files in %s)\n', nSites, ...
    sum(~cellfun(@isempty, bdc(siteIds))), ftDir);

pool = start_pool(nWorkers, fullfile(outDir, 'jobs', sprintf('%s_%s_%d', cfgName, tag, feature('getpid'))));

wBlock = str2double(env_or('DF_WBLOCK', '18'));
opts = struct('windowDays', 30, 'thSweep', 5:1:40, 'withheldFrac', wFrac, ...
    'withheldBlock', wBlock, 'keepBg', saveBg);
summary = table();

for m = 1:numel(methods)
    method = methods{m};
    [p, mOpts] = revision_config(cfgName, method, tunedDir);
    o = opts;
    o.nEns = mOpts.nEns;
    o.nPart = mOpts.nPart;
    o.spinup = mOpts.spinup;
    if ~isnan(overN), o.nEns = overN; o.nPart = overN; end
    if ~isnan(overNw), p.Nw = overNw; end
    if ~isnan(overInfl), p.covInfl = overInfl; end
    if strcmp(env_or('DF_AHI_ONLY', '0'), '1'), p.ahiOnly = true; end
    stochastic = any(strcmp(method, {'EnKF', 'SIR'}));
    seeds = 1:(stochastic * (nSeeds - 1) + 1);
    runs = cell(numel(seeds), 1);
    for si = 1:numel(seeds)
        tSeed = tic;
        R = cell(nSites, 1);
        bdcSites = bdc(siteIds);
        parfor i = 1:nSites
            q = p;
            q.seed = 10000 * seeds(si) + siteIds(i);  % site ids < 10000, so seeds are unique
            oi = o;
            oi.withheldSeed = 50000 + siteIds(i);
            R{i} = revision_eval_site(load_ft_site(siteIds(i), ftDir), bdcSites{i}, method, q, oi);
        end
        runs{si} = R;
        row = aggregate_runs(R, cfgName, tag, method, seeds(si), o, p);
        summary = [summary; row]; %#ok<AGROW>
        fprintf('%-6s seed %2d | F1 %.3f (TP %d FP %d FN %d) | fit RMSE AHI %.2f K | withheld RMSE %.2f K | %.0f s\n', ...
            method, seeds(si), row.F1, row.TP, row.FP, row.FN, row.rmseFitAHI, row.rmseWithheld, toc(tSeed));
    end
    save(fullfile(outDir, sprintf('eval_%s_%s_%s.mat', cfgName, tag, method)), ...
        'runs', 'siteIds', 'p', 'o', 'seeds', '-v7.3');
end
writetable(summary, fullfile(outDir, sprintf('summary_%s_%s.csv', cfgName, tag)));
fprintf('done %s\n', char(datetime('now')));
diary off;

%% ---------------------------------------------------------------------
function row = aggregate_runs(R, cfgName, tag, method, seed, o, p)
afba = sum(cell2mat(cellfun(@(r) r.afba, R, 'UniformOutput', false)), 1);
bright = sum(cell2mat(cellfun(@(r) r.bright, R, 'UniformOutput', false)), 1);
fitSSE = sum(cell2mat(cellfun(@(r) r.fitSSE, R, 'UniformOutput', false)), 1);
fitN = sum(cell2mat(cellfun(@(r) r.fitN, R, 'UniformOutput', false)), 1);
wSSE = sum(cellfun(@(r) r.wSSE, R));
wN = sum(cellfun(@(r) r.wN, R));
burned = cellfun(@(r) r.site.burned, R);
hit = cellfun(@(r) r.site.hit, R);
[P_, R_, F1] = prf(afba);
row = table(string(cfgName), string(tag), string(method), seed, o.nEns, o.nPart, p.Nw, ...
    afba(1), afba(2), afba(3), P_, R_, F1, afba(2) / max(afba(1) + afba(2), 1), ...
    bright(1), bright(2), bright(3), sum(burned & hit), sum(~burned & hit), ...
    sum(burned & ~hit), sum(~burned & ~hit), sqrt(fitSSE(1) / fitN(1)), ...
    sqrt(fitSSE(2) / fitN(2)), sqrt(fitSSE(3) / fitN(3)), sqrt(wSSE / wN), wN, ...
    mean(cellfun(@(r) r.runtime, R)), ...
    'VariableNames', {'config', 'tag', 'method', 'seed', 'nEns', 'nPart', 'Nw', ...
    'TP', 'FP', 'FN', 'Precision', 'Recall', 'F1', 'FAR', 'brightTP', 'brightFP', ...
    'brightFN', 'siteTP', 'siteFP', 'siteFN', 'siteTN', 'rmseFitAHI', 'rmseFitAMI', ...
    'rmseFitSLSTR', 'rmseWithheld', 'nWithheld', 'runtimePerSite'});
end

function [P_, R_, F1] = prf(c)
P_ = c(1) / max(c(1) + c(2), 1);
R_ = c(1) / max(c(1) + c(3), 1);
F1 = 2 * P_ * R_ / max(P_ + R_, eps);
end

function v = env_or(name, default)
v = getenv(name);
if isempty(v), v = default; end
end
