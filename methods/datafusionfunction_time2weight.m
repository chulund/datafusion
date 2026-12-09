function weight = datafusionfunction_time2weight(time_diff)
% DATAFUSIONFUNCTION_TIME2WEIGHT Temporal weight from time difference.
%
% Linear decay from 1 (simultaneous) to 0 at half the DTC period (12 hours).
%
% INPUT:  time_diff - Time difference (duration or minutes as double)
% OUTPUT: weight    - Temporal weight (0 to 1)

if isduration(time_diff)
    time_diff = abs(double(minutes(time_diff)));
end

time_diff = abs(time_diff);
half_period = 12 * 60;  % 12 hours in minutes

if time_diff >= half_period
    weight = 0;
else
    weight = 1 - (time_diff / half_period);
end
end
