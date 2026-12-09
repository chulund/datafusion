function [p, opts] = revision_config(name, method, tunedDir)
%% revision_config - Settings of each method
%
% 'revised_labelfree' is the configuration used in the paper: exact 4D-Var with a
% background term between windows, the innovation test against the forecast in every
% method, sensor shares computed after the consensus test, a common initial variance
% P0, N = 51, and no BRIGHT flag in the method inputs (apply_fire_mask_option.m).
% 'revised' is the same with the BRIGHT flag in the inputs. 'submission' holds the
% settings of version 1 of this code. With tunedDir, the tuned settings of the method
% (tuning_<method>.mat) replace the defaults; the paper uses data/tuning.
%
% Input:
%   name     - 'revised_labelfree', 'revised' or 'submission'
%   method   - 'KF', 'EnKF', 'SIR', '4DVar' or 'DTC'
%   tunedDir - (optional) folder with tuning_<method>.mat files
%
% Output:
%   p    - parameter struct for the wrappers (thFire = detection threshold)
%   opts - run options: nEns, nPart, spinup (epochs excluded from scoring)

p = struct('variance_base', 152.17, 'deltaT_night', 50.52, 'deltaT_day', 89.0, ...
    'kFire', 13.1, 'epsConsensus', 28.7, 'thFire', 25.0, 'Qww', 0.015, ...
    'trimPerc', 0.28, 'w_him', 0.25, 'w_gk2a', 0.25, 'w_s7', 0.50, 'H_sys', 0.4, ...
    'stepSize', 0.00018, 'Nw', 2, 'noiseScale', 1.4, 'covInfl', 1.5);
opts = struct('nEns', 51, 'nPart', 100, 'spinup', 0);

switch name
    case 'submission'
        % defaults above
    case {'revised', 'revised_labelfree'}
        p.H_sys = 1;
        p.noiseScale = 1;
        p.covInfl = 1;
        p.solver = 'exact';
        p.background = 'cycled';
        p.qcInnov = 'forecast';
        p.shareAfterConsensus = true;
        p.P0 = 10;
        % DTC baseline stays the forecast model run without assimilation
        % (p.dtcBaseline = 'curve' would score the DTC curve itself instead)
        p.labelFree = strcmp(name, 'revised_labelfree');
        opts.nPart = 51;
        opts.spinup = 500;
        if nargin >= 3 && ~isempty(tunedDir)
            f = fullfile(tunedDir, sprintf('tuning_%s.mat', method));
            if isfile(f)
                S = load(f, 'bestParams');
                for v = fieldnames(S.bestParams)'
                    p.(v{1}) = S.bestParams.(v{1});
                end
            end
        end
    otherwise
        error('revision_config: unknown configuration %s', name);
end
p.Q_process = p.Qww;
p.Q_base = p.Qww;
end
