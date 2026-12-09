function build_ft_sites(siteDirs)
%% build_ft_sites - Write one FusionTable file per site for the evaluation scripts
%
% Input:
%   siteDirs - (optional) cellstr of site folders with the four input CSV files
%              (default: data/example_site_*). Folder names end in the site id.
% Output: <DF_FT_DIR>/site_XXXX.mat (variable FT)

P = df_paths();
if nargin < 1
    d = dir(fullfile(P.root, 'data', 'example_site_*'));
    siteDirs = fullfile({d.folder}, {d.name});
end
if ~exist(P.ftDir, 'dir'), mkdir(P.ftDir); end
for i = 1:numel(siteDirs)
    sid = str2double(regexp(siteDirs{i}, '\d+$', 'match', 'once'));
    FT = create_fusion_table(load_site_data(siteDirs{i}), false);
    save(fullfile(P.ftDir, sprintf('site_%04d.mat', sid)), 'FT', '-v7');
end
fprintf('wrote %d site files to %s\n', numel(siteDirs), P.ftDir);
end
