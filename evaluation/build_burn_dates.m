function bdc = build_burn_dates(baFile, maxSiteId)
%% build_burn_dates - Unique burn dates per site from the generalized BA table
%
% Burn dates from MCD64A1 and
% VNP64A1 are shifted to the start of the day and deduplicated.
%
% Input:
%   baFile    - generalized_burn_area_by_site.csv
%   maxSiteId - length of the returned cell array
%
% Output:
%   bdc - cell array; bdc{sid} holds the site's unique burn dates (empty if unburned)

if nargin < 2, maxSiteId = 1400; end
opts = detectImportOptions(baFile);
opts = setvaropts(opts, 'burn_date', 'InputFormat', 'yyyy-MM-dd');
T = readtable(baFile, opts);
bdc = cell(maxSiteId, 1);
for sid = unique(T.site_id)'
    d = T.burn_date(T.site_id == sid);
    if ~isdatetime(d), d = datetime(d, 'ConvertFrom', 'datenum'); end
    bdc{sid} = unique(dateshift(d, 'start', 'day'));
end
end
