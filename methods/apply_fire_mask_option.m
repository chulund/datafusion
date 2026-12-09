function FT = apply_fire_mask_option(FT, p)
%% apply_fire_mask_option - Optionally remove reference-label information from method inputs
%
% With p.labelFree = true (the setting used in the paper), the method inputs do
% not use the BRIGHT fire flag (FT.HimFMA): HimMIR is rebuilt from HimRAW with the
% cloud mask (HimCMA == 0) and the 260-350 K range, and the flag is cleared in the
% method's local copy. Evaluation code keeps its own copy. Without p.labelFree, AHI
% and AMI observations at flagged epochs are left out. The DTC forecast model was
% fitted with a BRIGHT fire mask in both cases.
%
% Input:
%   FT - FusionTable struct
%   p  - Parameter struct
%
% Output:
%   FT - FusionTable for the method

if isfield(p, 'labelFree') && p.labelFree
    him = FT.HimRAW;
    him(FT.HimCMA ~= 0 | him < 260 | him > 350) = NaN;
    FT.HimMIR = him;
    FT.HimFMA(:) = 0;
end
% Ablation: p.ahiOnly = true removes AMI and SLSTR from the method inputs
if isfield(p, 'ahiOnly') && p.ahiOnly
    FT.Gk2aMIR(:) = NaN;
    FT.S7MIR(:) = NaN;
    if isfield(FT, 'Gk2aValid'), FT.Gk2aValid(:) = false; end
    if isfield(FT, 'S7Valid'), FT.S7Valid(:) = false; end
end
end
