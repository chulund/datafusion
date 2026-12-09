function FT = withhold_epochs(FT, idx)
%% withhold_epochs - Remove all sensor observations at selected epochs
%
% Used for the withheld-period check (Section 3.7 of the paper): the methods never
% see AHI, AMI or SLSTR data at these epochs, so the AHI observation there can
% score the background where nothing was assimilated.
%
% Input:
%   FT  - FusionTable struct
%   idx - epoch indices (or logical mask) to withhold
%
% Output:
%   FT - FusionTable with the observations and validity flags cleared

FT.HimMIR(idx) = NaN;
FT.HimRAW(idx) = NaN;   % the label-free option rebuilds HimMIR from HimRAW
FT.Gk2aMIR(idx, :) = NaN;
FT.S7MIR(idx, :) = NaN;
if isfield(FT, 'Gk2aValid'), FT.Gk2aValid(idx, :) = false; end
if isfield(FT, 'S7Valid'), FT.S7Valid(idx, :) = false; end
end
