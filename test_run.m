%% test_run.m — Quick non-interactive test of the fusion pipeline
% Runs all 5 methods on site 0618 to verify the pipeline
addpath(fileparts(mfilename('fullpath')));
baseDir = fileparts(mfilename('fullpath'));

methods = {'KF','EnKF','4DVar','SIR','DTC'};
for m = 1:numel(methods)
    clearvars cfg;
    cfg.siteDir    = fullfile(baseDir, 'data', 'example_site_0618');
    cfg.method     = methods{m};
    cfg.useOptimal = true;
    cfg.fixedSeed  = 42;
    cfg.plotFigures = false;
    cfg.outputDir  = fullfile(baseDir, 'output');
    run_fusion;
end
