%% test_run.m - Run every method on both example sites and compare with stored values
%
% Expected values: data/results/example_site_check.csv (fit RMSE against AHI and number of
% detections at 25 K, seed 42). If the file does not exist, this script writes it.

setup_paths;
checkFile = fullfile(repoRoot, 'data', 'results', 'example_site_check.csv');
T = table();
for siteCell = {'example_site_0007', 'example_site_0618'}
    for methodCell = {'KF', 'EnKF', 'SIR', '4DVar', 'DTC'}
        cfg = struct('siteDir', fullfile(repoRoot, 'data', siteCell{1}), 'method', methodCell{1}, ...
            'seed', 42, 'plotFigures', false, 'outputDir', fullfile(repoRoot, 'output'));
        run_fusion;
        T = [T; table(string(siteCell{1}), string(methodCell{1}), rmseFit, sum(fireMask), ...
            'VariableNames', {'site', 'method', 'rmse_fit_ahi', 'detections'})]; %#ok<AGROW>
    end
end
if isfile(checkFile)
    E = readtable(checkFile, 'TextType', 'string');
    same = isequal(E.site, T.site) && isequal(E.method, T.method) && ...
        all(abs(E.rmse_fit_ahi - T.rmse_fit_ahi) < 1e-3) && isequal(E.detections, T.detections);
    if ~same
        disp(E); disp(T);
        error('test_run: results differ from %s', checkFile);
    end
    fprintf('test_run: all %d results match the stored values\n', height(T));
else
    writetable(T, checkFile);
    fprintf('test_run: wrote %s\n', checkFile);
end
