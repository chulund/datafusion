function negF1 = revision_objective(x, myFT, myIds, method, pBase, opts)
%% revision_objective - Training objective for per-method Bayesian tuning
%
% Detection-level F1 against the BA-validated BRIGHT flag (FT.HimFMA) on the training
% sites, excluding the first 500 epochs (spin-up). EnKF and SIR use a fixed seed per
% site (common random numbers), so the objective is deterministic. Each pool worker
% keeps its own share of the sites (Composite myFT).
%
% Input:
%   x      - one-row table from bayesopt
%   myFT   - Composite: each worker's FusionTables
%   myIds  - Composite: each worker's site ids (same order as myFT)
%   method - 'KF', 'EnKF', 'SIR' or '4DVar'
%   pBase  - parameter struct from revision_config('revised', method)
%   opts   - nEns, nPart, spinup
%
% Output:
%   negF1 - negative F1 (bayesopt minimises)

p = pBase;
for v = x.Properties.VariableNames
    p.(v{1}) = x.(v{1});
end
p.Q_process = p.Qww;
p.Q_base = p.Qww;

spmd
    c = zeros(1, 3);
    for i = 1:numel(myIds)
        c = c + site_counts(myFT{i}, myIds(i), method, p, opts);
    end
    c = spmdPlus(c);
end
c = c{1};
prec = c(1) / (c(1) + c(2) + eps);
rec = c(1) / (c(1) + c(3) + eps);
negF1 = -2 * prec * rec / (prec + rec + eps);
end

function c = site_counts(FT, sid, method, p, opts)
% The verification mask does not depend on the candidate's output: a missing
% background (or a failed run) counts as no detection, so reference fires
% stay in the denominator and failures are penalised.
ref = logical(FT.HimFMA(:));
ok = ~isnan(FT.HimRAW(:));
ok(1:min(opts.spinup, numel(ok))) = false;
p.seed = 100000 + sid;
try
    switch method
        case 'KF',    bg = wrapper_KF(FT, p, true);
        case 'EnKF',  bg = wrapper_EnKF(FT, p, true, opts.nEns);
        case 'SIR',   bg = wrapper_SIR(FT, p, true, opts.nPart);
        case '4DVar', bg = wrapper_4DVar(FT, p, true);
    end
    bg = bg(:);
catch ME
    warning('revision_objective:failed', 'site %d %s: %s', sid, method, ME.message);
    bg = NaN(size(ref));
end
det = ~isnan(bg) & (FT.HimRAW(:) - bg) >= p.thFire;
c = [sum(det & ref & ok), sum(det & ~ref & ok), sum(~det & ref & ok)];
end
