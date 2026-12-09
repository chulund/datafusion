function pool = start_pool(nWorkers, jobDir)
%% start_pool - Start a process pool with its own job storage folder
%
% Several MATLAB sessions on one machine share ~/.matlab/local_cluster_jobs
% by default, and pools started at the same moment then collide. Each session
% gets its own job folder here. nWorkers may exceed the physical core count
% (for example to use hyperthreads).
%
% Input:
%   nWorkers - number of workers
%   jobDir   - folder for this session's job files (created if missing)
%
% Output:
%   pool - the parallel pool

pool = gcp('nocreate');
if ~isempty(pool), return; end
if ~exist(jobDir, 'dir'), mkdir(jobDir); end
c = parcluster('Processes');
c.JobStorageLocation = jobDir;
c.NumWorkers = max(c.NumWorkers, nWorkers);
pool = parpool(c, nWorkers);
end
