%% run_revision_tuning.m - Bayesian tuning of each method
%
% Each method is tuned separately on the 178 training sites: up to 4 batches of 50
% evaluations, ranges halved around the best point after each batch, early stop below
% 1% improvement. EnKF and SIR use a fixed seed per site. The detection threshold is
% fixed at 25 K (DF_FIX), as in the paper.
%
% Environment variables:
%   DF_CONFIG   configuration (default 'revised_labelfree'; see revision_config.m)
%   DF_METHODS  comma list (default 'KF,EnKF,SIR,4DVar')
%   DF_WORKERS  parallel workers (default min(16, physical cores))
%   DF_ITERS    evaluations per batch (default 50)
%   DF_BATCHES  maximum batches (default 4)
%   DF_SUBSET   use only the first n training sites (quick tests; default all)
%   DF_FIX      parameters held fixed instead of tuned (default 'thFire=25')
%   DF_INIT_FROM  tuning_<method>.mat in DF_TUNED_DIR whose best point seeds the
%               first batch (e.g. 'KF'); values are clipped to the ranges
% Output: <DF_OUT_DIR>/tuning/tuning_<method>.mat and a log file.

P = df_paths();
cfgName  = env_or('DF_CONFIG', 'revised_labelfree');
methods  = strsplit(env_or('DF_METHODS', 'KF,EnKF,SIR,4DVar'), ',');
nWorkers = str2double(env_or('DF_WORKERS', num2str(min(16, feature('numcores')))));
itersPerBatch = str2double(env_or('DF_ITERS', '50'));
maxBatches = str2double(env_or('DF_BATCHES', '4'));
subsetN  = str2double(env_or('DF_SUBSET', 'Inf'));
outDir = fullfile(P.out, 'tuning');
if ~exist(outDir, 'dir'), mkdir(outDir); end
diary(fullfile(outDir, sprintf('log_tuning_%s_%s.txt', strjoin(methods, '-'), ...
    char(datetime('now', 'Format', 'yyyyMMdd_HHmmss')))));
[~, gitHash] = system('git rev-parse HEAD');
fprintf('commit %s', gitHash);
fprintf('config %s | MATLAB %s\n', cfgName, version);

S = load(fullfile(P.matfile, 'site_split.mat'), 'train_site_ids');
siteIds = S.train_site_ids(:);
ftDir = P.ftDir;
keep = arrayfun(@(s) isfile(fullfile(ftDir, sprintf('site_%04d.mat', s))), siteIds);
siteIds = siteIds(keep);
if ~all(keep)
    warning('Only %d of %d training sites have a site file in %s; the paper used all of them.', ...
        sum(keep), numel(keep), ftDir);
end
if isfinite(subsetN), siteIds = siteIds(1:subsetN); end
fprintf('%d training sites\n', numel(siteIds));

pool = start_pool(nWorkers, fullfile(outDir, 'jobs', sprintf('%s_%d', strjoin(methods, '-'), feature('getpid'))));
% Each worker keeps its own share of the sites for the whole run
spmd
    myIds = siteIds(spmdIndex:spmdSize:numel(siteIds));
    myFT = cell(numel(myIds), 1);
    for j = 1:numel(myIds)
        myFT{j} = load_ft_site(myIds(j), ftDir);
    end
end

baseRanges = struct('kFire', [1, 30], 'deltaT_day', [30, 120], 'epsConsensus', [1, 60], ...
    'trimPerc', [0, 0.45], 'thFire', [5, 40], 'Qww', [1e-5, 10]);
fixed = struct();
for kv = strsplit(env_or('DF_FIX', 'thFire=25'), ',')
    if isempty(kv{1}), continue; end
    pair = strsplit(kv{1}, '=');
    fixed.(strtrim(pair{1})) = str2double(pair{2});
end
for n = fieldnames(fixed)'
    baseRanges = rmfield(baseRanges, n{1});
    fprintf('fixed %s = %g\n', n{1}, fixed.(n{1}));
end

for m = 1:numel(methods)
    method = methods{m};
    [pBase, mOpts] = revision_config(cfgName, method);
    for n = fieldnames(fixed)', pBase.(n{1}) = fixed.(n{1}); end
    oOpts = struct('nEns', mOpts.nEns, 'nPart', mOpts.nPart, 'spinup', mOpts.spinup);
    ranges = baseRanges;
    if strcmp(method, 'EnKF'), ranges.covInfl = [1, 1.3]; end
    objFun = @(x) revision_objective(x, myFT, myIds, method, pBase, oOpts);

    tMethod = tic;
    bestF1 = 0; bestX = []; history = table();
    initFrom = env_or('DF_INIT_FROM', '');
    if ~isempty(initFrom)
        I = load(fullfile(env_or('DF_TUNED_DIR', outDir), sprintf('tuning_%s.mat', initFrom)), 'bestParams');
        x0 = table();
        for n = fieldnames(ranges)'
            v = ranges.(n{1})(1);
            if isfield(I.bestParams, n{1}), v = I.bestParams.(n{1}); end
            x0.(n{1}) = min(max(v, ranges.(n{1})(1)), ranges.(n{1})(2));
        end
        bestX = x0;
        fprintf('%-6s first batch seeded from %s optimum\n', method, initFrom);
    end
    for batch = 1:maxBatches
        rng(42, 'twister');
        args = {'MaxObjectiveEvaluations', itersPerBatch, ...
            'AcquisitionFunctionName', 'expected-improvement-plus', ...
            'IsObjectiveDeterministic', true, 'UseParallel', false, ...
            'Verbose', 0, 'PlotFcn', []};
        if ~isempty(bestX), args = [args, {'InitialX', bestX}]; end %#ok<AGROW>
        res = bayesopt(objFun, make_vars(ranges), args{:});
        h = res.XTrace;
        h.F1 = -res.ObjectiveTrace;
        h.batch = repmat(batch, height(h), 1);
        history = [history; h]; %#ok<AGROW>
        batchF1 = -res.MinObjective;
        improvement = (batchF1 - bestF1) / max(bestF1, eps);
        if batchF1 > bestF1 || isempty(bestX)
            bestF1 = batchF1;
            bestX = res.XAtMinObjective;
        end
        fprintf('%-6s batch %d: best F1 %.4f (overall %.4f) | %.1f min\n', ...
            method, batch, batchF1, bestF1, toc(tMethod) / 60);
        if batch > 1 && improvement < 0.01
            fprintf('%-6s early stop (improvement %.2f%%)\n', method, 100 * improvement);
            break;
        end
        ranges = narrow_ranges(ranges, bestX, 0.5);
    end
    bestParams = table2struct(bestX);
    for n = fieldnames(fixed)', bestParams.(n{1}) = fixed.(n{1}); end
    methodTime = toc(tMethod);
    save(fullfile(outDir, sprintf('tuning_%s.mat', method)), 'bestParams', 'bestF1', ...
        'history', 'ranges', 'methodTime', 'gitHash', 'siteIds', 'pBase', 'cfgName');
    fprintf('%-6s done: F1 %.4f in %.1f min\n', method, bestF1, methodTime / 60);
    disp(bestParams);
end
diary off;

%% ---------------------------------------------------------------------
function vars = make_vars(R)
names = fieldnames(R);
vars = optimizableVariable.empty;
for i = 1:numel(names)
    if strcmp(names{i}, 'Qww')
        vars(end+1) = optimizableVariable(names{i}, R.(names{i}), 'Transform', 'log'); %#ok<AGROW>
    else
        vars(end+1) = optimizableVariable(names{i}, R.(names{i})); %#ok<AGROW>
    end
end
end

function R = narrow_ranges(R, best, factor)
for n = fieldnames(R)'
    r = R.(n{1});
    b = best.(n{1});
    if strcmp(n{1}, 'Qww')
        lr = log10(r);
        w = diff(lr) * factor;
        R.(n{1}) = 10 .^ [max(lr(1), log10(b) - w/2), min(lr(2), log10(b) + w/2)];
    else
        w = diff(r) * factor;
        R.(n{1}) = [max(r(1), b - w/2), min(r(2), b + w/2)];
    end
end
end

function v = env_or(name, default)
v = getenv(name);
if isempty(v), v = default; end
end
