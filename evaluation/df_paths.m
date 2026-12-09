function P = df_paths()
%% df_paths - Data and output folders for the evaluation scripts
%
% Environment variables (optional):
%   DF_OUT_DIR - output folder (default: <repository>/output)
%   DF_FT_DIR  - per-site FusionTable files site_XXXX.mat, written by
%                build_ft_sites.m (default: <repository>/ft_sites)
%
% Output:
%   P - struct with fields root, out, matfile, tuned, ftDir, baFile

P.root    = fileparts(fileparts(mfilename('fullpath')));
P.out     = env_or('DF_OUT_DIR', fullfile(P.root, 'output'));
P.matfile = fullfile(P.root, 'data');
P.tuned   = fullfile(P.root, 'data', 'tuning');
P.ftDir   = env_or('DF_FT_DIR', fullfile(P.root, 'ft_sites'));
P.baFile  = fullfile(P.root, 'data', 'burn_dates.csv');
end

function v = env_or(name, default)
v = getenv(name);
if isempty(v), v = default; end
end
