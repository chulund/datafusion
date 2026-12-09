function [x_opt_global, dg] = datafusion_4DVar_STS_table(FT, Nw, pars, verbose)
% datafusion_4DVar_STS_table — Table-based 4DVar with pre-computed STS weights
%
% Works on the fixed-size arrays of a FusionTable (create_fusion_table.m).
%
% Inputs:
%   FT      - FusionTable struct from create_fusion_table
%   Nw      - Window size (-1 for full window)
%   pars    - Parameter struct with tunable fields. Optional fields
%             (the paper uses 'exact', 'cycled' and 'forecast'; see revision_config.m):
%             solver      - 'gd' (fixed-step gradient descent, default) or
%                           'exact' (direct solve of the quadratic window cost)
%             background  - 'fixed' (window start held at the previous
%                           estimate, default) or 'cycled' (window start
%                           free, with a background term whose variance is
%                           the previous window's posterior variance)
%             coupleStart - true adds the model term linking the window
%                           start to its first state (default false; always
%                           on for 'cycled')
%             qcInnov     - 'forecast' gates observations against the
%                           background trajectory instead of the DTC
%   verbose - Boolean for debug output
%
% Outputs:
%   x_opt_global - Optimized state trajectory (Nx1)
%   dg           - (optional) per-window diagnostics: gradRel (final/initial
%                  gradient norm, 'gd' only) and Pend (posterior variance of
%                  the last state, 'exact' only)

if nargin < 4, verbose = false; end
if nargin < 2 || isempty(Nw), Nw = 2; end
solver = 'gd';
if isfield(pars, 'solver') && ~isempty(pars.solver), solver = pars.solver; end
cycled = isfield(pars, 'background') && strcmp(pars.background, 'cycled');
coupleStart = cycled || (isfield(pars, 'coupleStart') && pars.coupleStart);
gateForecast = isfield(pars, 'qcInnov') && strcmp(pars.qcInnov, 'forecast');
wantDiag = nargout > 1;
if coupleStart && ~strcmp(solver, 'exact')
    error('datafusion_4DVar_STS_table: background ''cycled'' and coupleStart need solver ''exact''');
end

%% ========== EXTRACT PARAMETERS ==========
variance_base = pars.variance_base;
Q_base = pars.Q_base;
maxIters = pars.maxIters;
stepSize = pars.stepSize;
kFire = pars.kFire;
deltaT_day = pars.deltaT_day;
deltaT_night = pars.deltaT_night;
epsConsensus = pars.epsConsensus;
trimPerc = pars.trimPerc;

if isfield(pars, 'weightCaps') && ~isempty(pars.weightCaps)
    cap_him  = pars.weightCaps(1);
    cap_gk2a = pars.weightCaps(2);
    cap_s7   = pars.weightCaps(3);
else
    cap_him = 0.25; cap_gk2a = 0.25; cap_s7 = 0.50;
end

%% ========== EXTRACT FROM FUSION TABLE ==========
N = FT.N;
DtcMIR = FT.DtcMIR;
T_ratio = FT.T_ratio;
isDay = FT.isDay;

HimMIR = FT.HimMIR;
HimFMA = FT.HimFMA;

Gk2aMIR = FT.Gk2aMIR;
W_raw_gk2a = FT.W_raw_gk2a;

S7MIR = FT.S7MIR;
W_raw_s7 = FT.W_raw_s7;

%% ========== BUILD MEASUREMENTS (using pre-computed weights) ==========
z_all = cell(1, N);
R_all = cell(1, N);

for k = 1:N
    flagDay = isDay(k);
    dtThr = deltaT_day * flagDay + deltaT_night * (~flagDay);

    meas_him = HimMIR(k);

    gk_mask = ~isnan(Gk2aMIR(k,:));
    use_firemask = (HimFMA(k) == 0);
    if use_firemask && any(gk_mask)
        meas_gk = mean(Gk2aMIR(k, gk_mask), 'omitnan');
        gk_hasdata = true;
    else
        meas_gk = NaN;
        gk_hasdata = false;
    end

    s7_mask = ~isnan(S7MIR(k,:));
    meas_s7 = mean(S7MIR(k, s7_mask), 'omitnan');

    reps = [meas_him, meas_gk, meas_s7];
    medRep = median(reps, 'omitnan');

    him_valid = ~isnan(meas_him) && abs(meas_him - medRep) <= epsConsensus;
    gk_valid  = gk_hasdata && abs(meas_gk - medRep) <= epsConsensus;
    s7_valid  = ~isnan(meas_s7) && abs(meas_s7 - medRep) <= epsConsensus;

    totalCap = cap_him*him_valid + cap_gk2a*gk_valid + cap_s7*s7_valid;

    if totalCap == 0
        z_all{k} = [];
        R_all{k} = [];
        continue;
    end

    share_him  = cap_him * him_valid / totalCap;
    share_gk2a = cap_gk2a * gk_valid / totalCap;
    share_s7   = cap_s7 * s7_valid / totalCap;

    z_meas = [];
    R_meas = [];

    %% --- HIMAWARI ---
    if him_valid
        if meas_him <= DtcMIR(k) + dtThr
            final_w = share_him;
            if gateForecast || abs(meas_him - DtcMIR(k)) <= kFire * sqrt(variance_base / final_w)
                z_meas(end+1) = meas_him;
                R_meas(end+1) = variance_base / final_w;
            end
        end
    end

    %% --- GK2A ---
    if gk_valid
        meas_vec = Gk2aMIR(k, gk_mask);
        w_raw_vec = W_raw_gk2a(k, gk_mask);

        n_gk = numel(meas_vec);
        if n_gk > 2
            [sorted_meas, sortIdx] = sort(meas_vec);
            drop = floor(trimPerc * n_gk);
            keepIdx = (1+drop):(n_gk-drop);
            meas_vec = sorted_meas(keepIdx);
            w_raw_vec = w_raw_vec(sortIdx(keepIdx));
        end

        sum_raw = sum(w_raw_vec);
        if sum_raw > 0
            final_weights = (w_raw_vec / sum_raw) * share_gk2a;
        else
            final_weights = repmat(share_gk2a / numel(meas_vec), size(meas_vec));
        end

        for i = 1:numel(meas_vec)
            vv = meas_vec(i);
            fw = final_weights(i);
            if vv <= DtcMIR(k) + dtThr
                if gateForecast || abs(vv - DtcMIR(k)) <= kFire * sqrt(variance_base / fw)
                    z_meas(end+1) = vv;
                    R_meas(end+1) = variance_base / fw;
                end
            end
        end
    end

    %% --- SENTINEL-3 S7 ---
    if s7_valid
        meas_vec = S7MIR(k, s7_mask);
        w_raw_vec = W_raw_s7(k, s7_mask);

        n_s7 = numel(meas_vec);
        if n_s7 > 2
            [sorted_meas, sortIdx] = sort(meas_vec);
            drop = floor(trimPerc * n_s7);
            keepIdx = (1+drop):(n_s7-drop);
            meas_vec = sorted_meas(keepIdx);
            w_raw_vec = w_raw_vec(sortIdx(keepIdx));
        end

        sum_raw = sum(w_raw_vec);
        if sum_raw > 0
            final_weights = (w_raw_vec / sum_raw) * share_s7;
        else
            final_weights = repmat(share_s7 / numel(meas_vec), size(meas_vec));
        end

        for i = 1:numel(meas_vec)
            vv = meas_vec(i);
            fw = final_weights(i);
            if vv <= DtcMIR(k) + dtThr
                if gateForecast || abs(vv - DtcMIR(k)) <= kFire * sqrt(variance_base / fw)
                    z_meas(end+1) = vv;
                    R_meas(end+1) = variance_base / fw;
                end
            end
        end
    end

    z_all{k} = z_meas;
    R_all{k} = R_meas;
end

%% ========== INITIAL VALUE ==========
if ~isnan(HimMIR(1))
    x0 = HimMIR(1);
elseif any(~isnan(Gk2aMIR(1,:)))
    x0 = Gk2aMIR(1, find(~isnan(Gk2aMIR(1,:)), 1));
elseif any(~isnan(S7MIR(1,:)))
    x0 = S7MIR(1, find(~isnan(S7MIR(1,:)), 1));
else
    x0 = 300;
end

x_opt_global = zeros(N+1, 1);
x_opt_global(1) = x0;

%% ========== WINDOW SETUP ==========
if Nw == -1
    winStarts = 1;
    winEnds = N;
else
    winStarts = 1:Nw:N;
    winEnds = min(winStarts + (Nw-1), N);
end

prevEndEpoch = 0;
B_prev = variance_base;  % background variance of the first window start ('cycled')
if isfield(pars, 'P0') && ~isempty(pars.P0), B_prev = pars.P0; end
dg = struct();
if wantDiag
    dg.gradRel = NaN(numel(winStarts), 1);
    dg.Pend = NaN(numel(winStarts), 1);
end

%% ========== MAIN WINDOW LOOP ==========
for iWin = 1:numel(winStarts)
    kStart = winStarts(iWin);
    kEnd = winEnds(iWin);
    Nwin = kEnd - kStart + 1;

    % Initial guess
    x_guess = zeros(Nwin+1, 1);
    if iWin == 1
        x_guess(1) = x_opt_global(1);
    else
        x_guess(1) = x_opt_global(prevEndEpoch+1);
    end
    for kk = 1:Nwin
        x_guess(kk+1) = T_ratio(kStart+kk-1) * x_guess(kk);
    end

    z_sub = z_all(kStart:kEnd);
    R_sub = R_all(kStart:kEnd);
    T_sub = T_ratio(kStart:kEnd);

    % Innovation gate against the background trajectory
    if gateForecast
        xf = x_guess(1);
        Pf = cycled * B_prev;
        for kk = 1:Nwin
            xf = T_sub(kk) * xf;
            Pf = T_sub(kk)^2 * Pf + Q_base;
            zK = z_sub{kk};
            if ~isempty(zK)
                keep = abs(zK - xf) <= kFire * sqrt(Pf + R_sub{kk});
                z_sub{kk} = zK(keep);
                R_sub{kk} = R_sub{kk}(keep);
            end
        end
    end

    if strcmp(solver, 'exact')
        [x_opt, Pend] = solve_window_exact(x_guess, z_sub, R_sub, T_sub, Q_base, ...
            cycled, coupleStart, B_prev);
        B_prev = Pend;
        if wantDiag, dg.Pend(iWin) = Pend; end
        x_opt_global(kStart+1:kEnd+1) = x_opt(2:end);
    else
        % Gradient descent optimization
        x_opt = x_guess;
        for iter = 1:maxIters
            [~, gradJ] = costFunction_and_Gradient_Weak4DVar(x_opt, z_sub, R_sub, T_sub, Q_base);
            if wantDiag && iter == 1, g0 = norm(gradJ); end
            x_opt = x_opt - stepSize * gradJ;
        end
        if wantDiag && maxIters > 0
            [~, gradJ] = costFunction_and_Gradient_Weak4DVar(x_opt, z_sub, R_sub, T_sub, Q_base);
            dg.gradRel(iWin) = norm(gradJ) / max(g0, eps);
        end
        x_opt_global(kStart:kEnd+1) = x_opt;
    end
    prevEndEpoch = kEnd;
end

x_opt_global = x_opt_global(2:end);

if verbose
    fprintf('[4DVar Table] Completed %d epochs with window size %d\n', N, Nw);
end

end

%% ========== EXACT WINDOW SOLVE ==========
function [x, Pend] = solve_window_exact(xg, z_sub, R_sub, T_sub, Q, cycled, coupleStart, B)
% Minimise the quadratic window cost directly. The Hessian is tridiagonal,
% so the solve is exact and costs O(window length). xg(1) is the window
% start; it is held fixed unless the background is cycled.
n = numel(xg);
d = zeros(n, 1);
e = zeros(n-1, 1);
g = zeros(n, 1);
for k = 1:n-1
    zK = z_sub{k};
    if ~isempty(zK)
        d(k+1) = d(k+1) + sum(1 ./ R_sub{k});
        g(k+1) = g(k+1) + sum(zK ./ R_sub{k});
    end
end
kFirst = 2 - coupleStart;  % 1 links the window start to the first state
for k = kFirst:n-1
    t = T_sub(k);
    d(k+1) = d(k+1) + 1/Q;
    d(k)   = d(k) + t^2/Q;
    e(k)   = e(k) - t/Q;
end
ridge = 1e-9;  % keeps the guess where a state has no information
d = d + ridge;
g = g + ridge * xg;
if cycled
    d(1) = d(1) + 1/B;
    g(1) = g(1) + xg(1)/B;
    A = spdiags([[e; 0], d, [0; e]], [-1 0 1], n, n);
    x = A \ g;
    v = A \ [zeros(n-1, 1); 1];
else
    A = spdiags([[e; 0], d, [0; e]], [-1 0 1], n, n);
    f = 2:n;
    x = xg;
    x(f) = A(f, f) \ (g(f) - A(f, 1) * xg(1));
    v = A(f, f) \ [zeros(n-2, 1); 1];
end
Pend = v(end);
end

%% ========== COST FUNCTION ==========
function [Jval, gradJ] = costFunction_and_Gradient_Weak4DVar(xVec, z_all, R_all, T_ratio, Qvar)
n = numel(xVec);
Jval = 0;
gradJ = zeros(n, 1);
epochsWindow = n - 1;

% Measurement term
for k = 1:epochsWindow
    xm = xVec(k+1);
    zK = z_all{k};
    Rk = R_all{k};
    for ii = 1:numel(zK)
        diff = xm - zK(ii);
        Jval = Jval + 0.5 * diff^2 / Rk(ii);
        gradJ(k+1) = gradJ(k+1) + diff / Rk(ii);
    end
end

% Model constraint term
for k = 2:epochsWindow
    diff = xVec(k+1) - T_ratio(k) * xVec(k);
    Jval = Jval + 0.5 * diff^2 / Qvar;
    gradJ(k+1) = gradJ(k+1) + diff / Qvar;
    gradJ(k) = gradJ(k) - T_ratio(k) * diff / Qvar;
end
end
