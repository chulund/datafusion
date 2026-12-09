%% export_section4_tables.m - Numbers for the revised Section 4 tables and figures
%
% Reads the evaluation files of one run and writes, per tag and method:
%   - fit RMSE against AHI, AMI and SLSTR (pooled over sites and seeds), withheld RMSE,
%     and the SD of per-site AHI RMSE
%   - BA-validated BRIGHT comparison: matched, unmatched, missed (seed means)
%   - threshold sweep: AF-BA F1 per threshold (seed-averaged counts)
%   - filter diagnostics (seed 1): median forecast variance and median gain over sites
%   - residuals (seed 1): median at BRIGHT reference epochs and at non-fire epochs, and the
%     share of each at or above 25 K
%
% Environment variables:
%   DF_RUN_DIR  run folder holding eval/ (required)
%   DF_CFG      configuration tag used in the file names (default: folder name)
% Output: <DF_RUN_DIR>/eval/section4_{summary,sweep}.csv

runDir = getenv('DF_RUN_DIR');
cfg = getenv('DF_CFG');
if isempty(cfg), [~, cfg] = fileparts(runDir); end
evalDir = fullfile(runDir, 'eval');
methods = {'KF', 'EnKF', 'SIR', '4DVar', 'DTC'};
tags = {'main', 'ahionly', 'n21', 'n101', 'n201', 'nw5', 'nw10', 'nw20', 'nw50'};

T = table();
W = table();
for t = 1:numel(tags)
    for m = 1:numel(methods)
        f = fullfile(evalDir, sprintf('eval_%s_%s_%s.mat', cfg, tags{t}, methods{m}));
        if ~isfile(f), continue; end
        S = load(f, 'runs', 'o', 'p');
        nSeed = numel(S.runs);
        fitSSE = zeros(1, 3); fitN = zeros(1, 3); wSSE = 0; wN = 0;
        br = zeros(nSeed, 3); sw = 0;
        for s = 1:nSeed
            R = S.runs{s};
            fitSSE = fitSSE + sum(cell2mat(cellfun(@(r) r.fitSSE, R, 'UniformOutput', false)), 1);
            fitN = fitN + sum(cell2mat(cellfun(@(r) r.fitN, R, 'UniformOutput', false)), 1);
            wSSE = wSSE + sum(cellfun(@(r) r.wSSE, R));
            wN = wN + sum(cellfun(@(r) r.wN, R));
            br(s, :) = sum(cell2mat(cellfun(@(r) r.bright, R, 'UniformOutput', false)), 1);
            sweeps = cellfun(@(r) r.sweep, R, 'UniformOutput', false);
            sw = sw + sum(cat(3, sweeps{:}), 3);
        end
        sw = sw / nSeed;
        rmse = sqrt(fitSSE ./ fitN);
        R1 = S.runs{1};
        siteRmse = cellfun(@(r) sqrt(r.fitSSE(1) / max(r.fitN(1), 1)), R1);
        [medVar, medGain] = deal(NaN);
        d = cellfun(@(r) r.diag, R1, 'UniformOutput', false);
        if isfield(d{1}, 'medFcstVar'), medVar = median(cellfun(@(x) x.medFcstVar, d), 'omitnan'); end
        if isfield(d{1}, 'medGain'), medGain = median(cellfun(@(x) x.medGain, d), 'omitnan'); end
        b = mean(br, 1);
        rb = cell2mat(cellfun(@(r) r.resBright(:), R1, 'UniformOutput', false));
        h = sum(cell2mat(cellfun(@(r) r.resHistNonFire, R1, 'UniformOutput', false)), 1);
        e = R1{1}.resEdges;
        c = cumsum(h) / sum(h);
        medNon = e(find(c >= 0.5, 1) + 1);   % upper edge of the median bin (1 K bins)
        non25 = sum(h(e(1:end-1) >= 25)) / sum(h);
        T = [T; table(string(tags{t}), string(methods{m}), nSeed, rmse(1), rmse(2), rmse(3), ...
            sqrt(wSSE / wN), std(siteRmse, 'omitnan'), b(1), b(2), b(3), medVar, medGain, ...
            numel(rb), median(rb), mean(rb >= 25), medNon, non25, ...
            'VariableNames', {'tag', 'method', 'seeds', 'rmse_ahi', 'rmse_ami', 'rmse_slstr', ...
            'rmse_withheld', 'sd_site_rmse_ahi', 'bright_matched', 'bright_unmatched', ...
            'bright_missed', 'med_fcst_var', 'med_gain', 'n_res_bright', 'med_res_bright', ...
            'frac_bright_ge25', 'med_res_nonfire_upper', 'frac_nonfire_ge25'})]; %#ok<AGROW>
        f1 = arrayfun(@(j) f1score(sw(j, :)), (1:size(sw, 1))');
        W = [W; table(repmat(string(tags{t}), numel(f1), 1), repmat(string(methods{m}), numel(f1), 1), ...
            S.o.thSweep(:), sw(:, 1), sw(:, 2), sw(:, 3), f1, ...
            'VariableNames', {'tag', 'method', 'th', 'tp', 'fp', 'fn', 'f1'})]; %#ok<AGROW>
    end
end
writetable(T, fullfile(evalDir, 'section4_summary.csv'));
writetable(W, fullfile(evalDir, 'section4_sweep.csv'));

% Per-site AHI fit RMSE for the main run (pooled over seeds per site), for the Fig. 2 box plot
Ssite = table();
for m = 1:numel(methods)
    f = fullfile(evalDir, sprintf('eval_%s_main_%s.mat', cfg, methods{m}));
    if ~isfile(f), continue; end
    S = load(f, 'runs', 'siteIds');
    sse = 0; n = 0;
    for s = 1:numel(S.runs)
        sse = sse + cellfun(@(r) r.fitSSE(1), S.runs{s});
        n = n + cellfun(@(r) r.fitN(1), S.runs{s});
    end
    Ssite = [Ssite; table(repmat(string(methods{m}), numel(S.siteIds), 1), S.siteIds(:), ...
        sqrt(sse(:) ./ max(n(:), 1)), 'VariableNames', {'method', 'site', 'rmse_fit_ahi'})]; %#ok<AGROW>
end
writetable(Ssite, fullfile(evalDir, 'section4_sites.csv'));
disp(T);
disp(W(W.tag == "main" & ismember(W.th, [5 10 15 20 22 24 25 26 28 30 35 40]), :));

function v = f1score(c)
p = c(1) / max(c(1) + c(2), 1);
r = c(1) / max(c(1) + c(3), 1);
v = 2 * p * r / max(p + r, eps);
end
