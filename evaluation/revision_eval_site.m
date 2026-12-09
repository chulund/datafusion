function r = revision_eval_site(FT, bDates, method, p, opts)
%% revision_eval_site - Run one method on one site and compute all revision metrics
%
% Input:
%   FT     - FusionTable struct
%   bDates - unique burn dates of the site (empty for unburned sites)
%   method - 'KF', 'EnKF', 'SIR', '4DVar' or 'DTC'
%   p      - parameter struct (revision_config); p.seed sets the RNG seed
%   opts   - nEns, nPart, windowDays, thSweep (K), withheldFrac, withheldBlock
%            (epochs per withheld block), withheldSeed, keepBg (store the
%            background series)
%
% Output:
%   r - struct of counts and sums that aggregate across sites:
%       afba [tp fp fn], sweep (nTh x 3), bright [tp fp fn], site outcome,
%       fit SSE and counts per sensor, withheld SSE and count, residuals at
%       BRIGHT reference epochs, residual histogram of non-fire epochs,
%       diagnostic summaries, runtime (s)

wd = opts.windowDays;
r = struct();

tStart = tic;
[bg, dg] = run_method(FT, method, p, opts);
r.runtime = toc(tStart);
bg = bg(:);

%% Detection and AF-BA agreement (epochs before opts.spinup are not scored)
himRAW = FT.HimRAW(:);
res = himRAW - bg;
post = true(size(bg));
post(1:min(opts.spinup, numel(post))) = false;
valid = ~isnan(res) & post;
det = valid & res >= p.thFire;
[r.afba(1), r.afba(2), r.afba(3)] = afba_site_metrics(det, FT.Time, bDates, wd);
r.sweep = zeros(numel(opts.thSweep), 3);
for j = 1:numel(opts.thSweep)
    [r.sweep(j, 1), r.sweep(j, 2), r.sweep(j, 3)] = ...
        afba_site_metrics(valid & res >= opts.thSweep(j), FT.Time, bDates, wd);
end

%% BA-validated BRIGHT reference and site-level outcome
refFire = logical(FT.HimFMA(:));
burnWin = false(size(bg));
for b = 1:numel(bDates)
    burnWin = burnWin | (FT.Time >= bDates(b) - days(wd) & FT.Time <= bDates(b) + days(1) - seconds(1));
end
refBright = refFire & burnWin;
r.bright = [sum(det & refBright), sum(det & ~refBright), sum(~det & refBright)];
if isempty(bDates)
    r.site = struct('burned', false, 'hit', any(det));
else
    r.site = struct('burned', true, 'hit', any(det & burnWin));
end

%% Residual distributions: BRIGHT reference epochs vs non-fire epochs
r.resBright = res(refBright & valid);
edges = -60:1:120;
r.resEdges = edges;
r.resHistNonFire = histcounts(res(~refFire & valid), edges);

%% Fit to assimilated observations (Table 3 definition: fire epochs excluded)
obs = {FT.HimMIR(:), mean(FT.Gk2aMIR, 2, 'omitnan'), mean(FT.S7MIR, 2, 'omitnan')};
r.fitSSE = zeros(1, 3);
r.fitN = zeros(1, 3);
for s = 1:3
    m = ~isnan(bg) & ~isnan(obs{s}) & ~refFire & post;
    r.fitSSE(s) = sum((bg(m) - obs{s}(m)).^2);
    r.fitN(s) = sum(m);
end

%% Separate check: withheld blocks (all sensors removed, AHI scores the background)
% Contiguous blocks, because single withheld epochs are bridged by the
% assimilated neighbours 10 min away. A block tests how well the background
% carries across a data gap, as it must during a fire when contaminated
% observations are rejected.
r.wSSE = 0; r.wN = 0;
if opts.withheldFrac > 0
    N = numel(bg);
    L = opts.withheldBlock;
    rs = RandStream('mt19937ar', 'Seed', opts.withheldSeed);
    starts = randperm(rs, N - L, round(opts.withheldFrac * N / L));
    inBlock = false(N, 1);
    for s = starts, inBlock(s:s+L-1) = true; end
    bgW = run_method(withhold_epochs(FT, inBlock), method, p, opts);
    bgW = bgW(:);
    w = inBlock & ~isnan(FT.HimMIR(:)) & ~refFire & ~isnan(bgW) & post;
    r.wSSE = sum((bgW(w) - FT.HimMIR(w)).^2);
    r.wN = sum(w);
end

%% Diagnostic summaries (filters only; common sample: non-fire epochs after spin-up)
r.diag = summarise_diag(dg, ~refFire & post);
if isfield(opts, 'keepBg') && opts.keepBg
    r.bg = single(bg);
end
end

function [bg, dg] = run_method(FT, method, p, opts)
dg = struct();
switch method
    case 'KF'
        [bg, dg] = wrapper_KF(FT, p, true);
    case 'EnKF'
        [bg, dg] = wrapper_EnKF(FT, p, true, opts.nEns);
    case 'SIR'
        [bg, dg] = wrapper_SIR(FT, p, true, opts.nPart);
    case '4DVar'
        [bg, dg] = wrapper_4DVar(FT, p, true);
    case 'DTC'
        if isfield(p, 'dtcBaseline') && strcmp(p.dtcBaseline, 'curve')
            bg = FT.DtcMIR(:);  % the DTC forecast curve itself
        else
            % KF with every observation rejected,
            % i.e. the DTC trajectory scaled to the first AHI observation
            q = p;
            q.Qww = 1000; q.H_sys = 0.001; q.kFire = 0; q.epsConsensus = 0;
            bg = wrapper_KF(FT, q, true);
        end
    otherwise
        error('revision_eval_site: unknown method %s', method);
end
end

function s = summarise_diag(dg, mask)
% Medians and calibration counts from the per-epoch diagnostics, over the
% epochs in mask (per-epoch fields only; 4D-Var fields are per window).
s = struct();
if isempty(fieldnames(dg)), return; end
if isfield(dg, 'fcstVar'), s.medFcstVar = median(dg.fcstVar(mask), 'omitnan'); end
if isfield(dg, 'gainTot')
    g = dg.gainTot(mask);
    s.medGain = median(g(g > 0), 'omitnan');
end
if isfield(dg, 'pitAhi')
    pit = dg.pitAhi(mask);
    pit = pit(~isnan(pit));
    s.pitHist = histcounts(pit, 0:0.1:1);
    s.cover90 = sum(pit > 0.05 & pit < 0.95);
    s.nPit = numel(pit);
end
if isfield(dg, 'neff')
    s.medNeff = median(dg.neff(mask), 'omitnan');
    s.fracResampled = mean(dg.resampled(mask));
end
if isfield(dg, 'Pend'), s.medPend = median(dg.Pend, 'omitnan'); end
if isfield(dg, 'gradRel'), s.medGradRel = median(dg.gradRel, 'omitnan'); end
end
