function [tp, fp, fn] = afba_site_metrics(detFire, times, bDates, windowDays)
%% afba_site_metrics - AF-BA agreement counts for one site and one method
%
% Definitions as in Section 3.7 of the paper:
%   TP (detection units): a detection with a burn date in [date(det), date(det)+window]
%   FP (detection units): any other detection (all detections at unburned sites)
%   FN (burn-event units): a burn date with no detection in [burn - window, burn]
%
% Input:
%   detFire    - logical detection mask (Nx1)
%   times      - datetime per epoch (Nx1)
%   bDates     - unique burn dates of the site (empty for unburned sites)
%   windowDays - matching window in days (30 in the paper)
%
% Output:
%   tp, fp, fn - counts

detDates = dateshift(times(detFire), 'start', 'day');
if isempty(bDates)
    tp = 0; fp = numel(detDates); fn = 0;
    return;
end
lag = days(bDates(:)' - detDates(:));          % nDet x nBurn, positive = burn after detection
inWin = lag >= 0 & lag <= windowDays;
tp = sum(any(inWin, 2));
fp = numel(detDates) - tp;
fn = sum(~any(inWin, 1));
end
