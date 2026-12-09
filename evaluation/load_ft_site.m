function FT = load_ft_site(sid, ftDir)
%% load_ft_site - Load one site's FusionTable written by split_ft_cache.m
%
% Input:
%   sid   - site id
%   ftDir - (optional) folder of site files (default df_paths().ftDir)
%
% Output:
%   FT - FusionTable struct, or [] when the site file does not exist

if nargin < 2
    P = df_paths();
    ftDir = P.ftDir;
end
f = fullfile(ftDir, sprintf('site_%04d.mat', sid));
if isfile(f)
    S = load(f, 'FT');
    FT = S.FT;
else
    FT = [];
end
end
