%% run_revision_timing.m - Serial single-thread runtime per method (cost comparison)
%
% Times each method once per validation site on one computational thread,
% after a warm-up run, and scales to one AHI scene over Australia: scene time = (wall time / epochs) x 1.6e6 pixels.
% Run when nothing else is using the machine.
%
% Environment variables:
%   DF_CONFIG     configuration (default 'revised_labelfree')
%   DF_TUNED_DIR  folder with tuning_<method>.mat (default data/tuning)
%   DF_METHODS    comma-separated methods (default KF,EnKF,SIR,4DVar,DTC)
%   DF_N, DF_NW   ensemble/particle size and 4D-Var window overrides (sensitivity)
%   DF_TAG        suffix of the output file (default none)
% Output: <DF_OUT_DIR>/eval/timing_<config>[_<tag>].csv (per site) and a printed summary.

maxNumCompThreads(1);
P = df_paths();
cfgName = env_or('DF_CONFIG', 'revised_labelfree');
tunedDir = env_or('DF_TUNED_DIR', P.tuned);
outDir = fullfile(P.out, 'eval');
if ~exist(outDir, 'dir'), mkdir(outDir); end
AUS_LAND_PIXELS = 1.6e6;

S = load(fullfile(P.matfile, 'site_split.mat'), 'val_site_ids');
ids = S.val_site_ids(:);
methods = strsplit(env_or('DF_METHODS', 'KF,EnKF,SIR,4DVar,DTC'), ',');
overN = str2double(env_or('DF_N', 'NaN'));
overNw = str2double(env_or('DF_NW', 'NaN'));
tag = env_or('DF_TAG', '');
T = table();
for m = 1:numel(methods)
    [p, o] = revision_config(cfgName, methods{m}, tunedDir);
    p.seed = 1;
    if ~isnan(overN), o.nEns = overN; o.nPart = overN; end
    if ~isnan(overNw), p.Nw = overNw; end
    first = true;
    for i = 1:numel(ids)
        FT = load_ft_site(ids(i));
        if isempty(FT), continue; end
        f = method_handle(methods{m}, FT, p, o);
        if first, f(); first = false; end   % warm-up
        tStart = tic;
        f();
        t = toc(tStart);
        T = [T; table(string(methods{m}), ids(i), FT.N, t, ...
            'VariableNames', {'method', 'site', 'epochs', 'seconds'})]; %#ok<AGROW>
    end
    r = T(T.method == methods{m}, :);
    scene = r.seconds ./ r.epochs * AUS_LAND_PIXELS;
    fprintf('%-6s %.3f s/site | %.1f +/- %.1f s per scene\n', methods{m}, mean(r.seconds), ...
        sum(r.seconds) / sum(r.epochs) * AUS_LAND_PIXELS, std(scene));
end
if ~isempty(tag), tag = ['_' tag]; end
writetable(T, fullfile(outDir, sprintf('timing_%s%s.csv', cfgName, tag)));

function f = method_handle(method, FT, p, o)
switch method
    case 'KF',    f = @() wrapper_KF(FT, p, true);
    case 'EnKF',  f = @() wrapper_EnKF(FT, p, true, o.nEns);
    case 'SIR',   f = @() wrapper_SIR(FT, p, true, o.nPart);
    case '4DVar', f = @() wrapper_4DVar(FT, p, true);
    case 'DTC'
        q = p; q.Qww = 1000; q.H_sys = 0.001; q.kFire = 0; q.epsConsensus = 0;
        f = @() wrapper_KF(FT, q, true);
end
end

function v = env_or(name, default)
v = getenv(name);
if isempty(v), v = default; end
end
