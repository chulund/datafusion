function pars = copy_revision_options(p, pars)
%% copy_revision_options - Pass optional revision settings from p to pars
%
% Copies seed, qcInnov, solver, background, coupleStart, maxIters, P0 and
% shareAfterConsensus when present in p. Absent fields keep the
% defaults documented in each method.
%
% Input:
%   p    - Parameter struct from the caller
%   pars - Method parameter struct being built by a wrapper
%
% Output:
%   pars - pars with the optional fields added

names = {'seed', 'qcInnov', 'solver', 'background', 'coupleStart', 'maxIters', ...
         'P0', 'shareAfterConsensus'};
for i = 1:numel(names)
    if isfield(p, names{i}), pars.(names{i}) = p.(names{i}); end
end
end
