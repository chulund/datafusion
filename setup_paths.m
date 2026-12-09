%% setup_paths.m - Add the repository folders to the MATLAB path
repoRoot = fileparts(mfilename('fullpath'));
addpath(repoRoot, fullfile(repoRoot, 'methods'), fullfile(repoRoot, 'evaluation'));
