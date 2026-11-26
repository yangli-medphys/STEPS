function evalRes = steps_polish_ipopt(patientName, opt)
% steps_polish_ipopt
%   IPOPT final polish of the STEPS plan on its OWN active-spot
%   support: same matRad 15-scenario worst-case IPOPT, same
%   plan_weights_D1_ringpenalty.csv objectives as the SPArcAES baseline
%   (robust_evaluation_matrad_15scen_ebest.m), but the optimization domain
%   is exactly the spot set that STEPS actually delivers (x_support > 0).
%   The delivery schedule (energy layers per control point) is untouched,
%   so BDT can only change via total MU and spots IPOPT sets to zero.
%
%   Support source: optimization\sculpt_active_<baseTag>.mat ('keep', logical
%   over the full dij domain), produced by steps_polish_export.py.
%
%   Outputs (results\<patient>\optimization\):
%     plan_w_sculpt_polish_<tag>.mat  (w_star on kept cols, keep, pln, cst, stf)
%     robust_eval_15scen_<tag>.mat    (evalRes)
%     optimization_summary_<tag>.csv
%   Log: logs\steps_polish_<tag>.log
%
%   opt.noPool=true (default) runs serially — the R2025b Threads pool
%   crashed (heap corruption / access violation);
%   serial is the verified-safe path.

if nargin < 2, opt = struct(); end
baselineCodeDir = 'baseline_code';
if ~isfield(opt, 'matRadRoot'), opt.matRadRoot = 'matRad'; end
if ~isfield(opt, 'dataRoot'),   opt.dataRoot   = 'data'; end
if ~isfield(opt, 'resultRoot'), opt.resultRoot = 'results'; end
if ~isfield(opt, 'csvPath'),    opt.csvPath    = fullfile(baselineCodeDir, 'plan_weights_D1_ringpenalty.csv'); end
if ~isfield(opt, 'nFractions'), opt.nFractions = 27; end
if ~isfield(opt, 'Dp'),         opt.Dp = 2.0; end
if ~isfield(opt, 'max_cpu_time'), opt.max_cpu_time = 86400; end
if ~isfield(opt, 'max_iter'),     opt.max_iter = 1000; end
if ~isfield(opt, 'noPool'),       opt.noPool = true; end
% B3 seed-stability / variant runs: baseTag names the input support
% (sculpt_active_<baseTag>.mat), tag names the polish outputs.
if ~isfield(opt, 'baseTag'),      opt.baseTag = 'steps'; end
if ~isfield(opt, 'tag'),          opt.tag = 'steps'; end

patientName = char(patientName);
dataDir     = fullfile(opt.dataRoot, [patientName '_robust']);
resultDir   = fullfile(opt.resultRoot, patientName);
optDir      = fullfile(resultDir, 'optimization');
logDir      = fullfile(resultDir, 'logs');

assert(exist(opt.matRadRoot, 'dir') == 7, 'matRad root not found: %s', opt.matRadRoot);
assert(exist(dataDir, 'dir') == 7, 'Patient data dir not found: %s', dataDir);
if ~exist(logDir, 'dir'), mkdir(logDir); end

logFile = fullfile(logDir, ['sculpt_polish_' opt.tag '.log']);
if exist(logFile, 'file'), delete(logFile); end
diary(logFile); diary on;

fprintf('\n============================================================\n');
fprintf('  steps_polish_ipopt (IPOPT polish on the STEPS active support)\n');
fprintf('  Patient : %s\n', patientName);
fprintf('  Time    : %s\n', datestr(now));
fprintf('============================================================\n\n');

% --- 0. plan weights (identical to baseline ebest) -------------------------
addpath(baselineCodeDir);
pw = load_plan_weights(opt.csvPath);
Dp         = opt.Dp;
nFractions = opt.nFractions;
totalDose  = Dp * nFractions;
fprintf('[0/6] Loaded plan weights from CSV. totalDose = %.2f Gy\n', totalDose);

addpath(genpath(opt.matRadRoot));
addpath(fileparts(mfilename('fullpath')));

baseDijName = ['Dij_data_72angles_Brain_Short' patientName '_MC_158'];
scenNames = { 'nominal', ...
    'range_down', 'range_up', ...
    'setup_x_down_range_down', 'setup_x_down_range_up', ...
    'setup_x_up_range_down',   'setup_x_up_range_up', ...
    'setup_y_down_range_down', 'setup_y_down_range_up', ...
    'setup_y_up_range_down',   'setup_y_up_range_up', ...
    'setup_z_down_range_down', 'setup_z_down_range_up', ...
    'setup_z_up_range_down',   'setup_z_up_range_up' };
dijFiles = cell(15, 1);
dijFiles{1}  = [baseDijName '.mat'];
for k = 2:15
    dijFiles{k} = [baseDijName '_Dij_' scenNames{k} '.mat'];
end
for k = 1:15
    fpath = fullfile(dataDir, dijFiles{k});
    assert(exist(fpath, 'file') == 2, 'Missing Dij file: %s', fpath);
end

% --- 1. nominal Dij template (ct/cst/pln/stf/dij_structure) ----------------
nominalDijPath = fullfile(dataDir, dijFiles{1});
fprintf('[1/6] Loading nominal Dij template: %s\n', nominalDijPath);
S1 = load(nominalDijPath, '-mat');
dij_struct_template = S1.dij_structure;
ct  = S1.ct;
cst = S1.cst;
pln = S1.pln;
stf = S1.stf;
idxHelpers = {'idx_CTV', 'idx_BrainStem', 'idx_Eye_L', 'idx_Eye_R', ...
              'idx_OpticNerve_L', 'idx_OpticNerve_R', 'idx_OpticChiasm', ...
              'idx_Lens_L', 'idx_Lens_R', 'idx_Cochlea_L', 'idx_Cochlea_R'};
evalRes = struct();
for k = 1:numel(idxHelpers)
    if isfield(S1, idxHelpers{k})
        evalRes.(idxHelpers{k}) = S1.(idxHelpers{k});
    end
end
clear S1;
fprintf('      ct cubeDim=%s, stf beams=%d, bixels=%d\n', ...
    mat2str(ct.cubeDim), numel(stf), sum([stf.totalNumOfBixels]));

% --- 2. CTV/OAR marking + CSV weights (identical to baseline ebest) --------
idxCTV_row = [];
for r = 1:size(cst, 1)
    nm = cst{r, 2};
    if isempty(nm), continue; end
    nmLower = lower(strrep(strrep(nm, '_', ''), ' ', ''));
    if strcmp(nmLower, 'ctv') || strcmp(nmLower, 'gtv') || ...
       (length(nmLower) >= 3 && (strncmp(nmLower, 'ctv', 3) || strncmp(nmLower, 'gtv', 3)))
        idxCTV_row(end+1) = r; %#ok<AGROW>
    end
end
assert(~isempty(idxCTV_row), 'No CTV found in cst');
fprintf('      CTV at cst row(s): %s\n', mat2str(idxCTV_row));
for r = 1:size(cst, 1)
    if any(r == idxCTV_row), cst{r, 3} = 'TARGET'; else, cst{r, 3} = 'OAR'; end
end
for r = 1:size(cst, 1)
    if ~any(r == idxCTV_row) && ~isempty(cst{r, 6})
        cst{r, 6} = {};
    end
end

fprintf('[2/6] Applying plan weights from CSV to cst\n');
normKey = @(nm) lower(strrep(strrep(nm, '_', ''), ' ', ''));
for r = idxCTV_row
    cst{r, 6} = {};
    objDmax = DoseObjectives.matRad_MaxDVH(pw.ctv.dmax.penalty, pw.ctv.dmax.doseGy, pw.ctv.dmax.pct);
    objDmax.robustness = pw.ctv.dmax.robustness;
    cst{r, 6}{end+1} = objDmax;
    objD95 = DoseObjectives.matRad_MinDVH(pw.ctv.d95.penalty, pw.ctv.d95.doseGy, pw.ctv.d95.pct);
    objD95.robustness = pw.ctv.d95.robustness;
    cst{r, 6}{end+1} = objD95;
    if isfield(pw.ctv, 'squaredDeviation')
        objSD = DoseObjectives.matRad_SquaredDeviation(pw.ctv.squaredDeviation.penalty, pw.ctv.squaredDeviation.doseGy);
        objSD.robustness = pw.ctv.squaredDeviation.robustness;
        cst{r, 6}{end+1} = objSD;
    end
    if isfield(pw.ctv, 'squaredOverdosing')
        objSO = DoseObjectives.matRad_SquaredOverdosing(pw.ctv.squaredOverdosing.penalty, pw.ctv.squaredOverdosing.doseGy);
        objSO.robustness = pw.ctv.squaredOverdosing.robustness;
        cst{r, 6}{end+1} = objSO;
    end
    if isempty(cst{r, 5}), cst{r, 5} = {totalDose}; end
end
for r = 1:size(cst, 1)
    nm = cst{r, 2};
    if isempty(nm), continue; end
    key = normKey(nm);
    if length(key) >= 4 && strcmp(key(1:4), 'ring')
        idx = str2double(key(5:end));
        if isfinite(idx) && idx >= 1 && idx <= numel(pw.ring) && ~isempty(pw.ring(idx).name)
            ring = pw.ring(idx);
            obj = DoseObjectives.matRad_MaxDVH(ring.penalty, ring.doseGy, ring.pct);
            obj.robustness = ring.robustness;
            cst{r, 6} = {obj};
            if isempty(cst{r, 5}), cst{r, 5}.Priority = 2; end
            fprintf('      Ring row %d (%s): Dmax{%g,%g%%} PEN=%g\n', r, nm, ring.doseGy, ring.pct, ring.penalty);
        end
    end
end
for r = 1:size(cst, 1)
    if any(r == idxCTV_row), continue; end
    nm = cst{r, 2};
    if isempty(nm), continue; end
    key = normKey(nm);
    hit = find(strcmp(key, pw.oarKeys), 1);
    if ~isempty(hit)
        oar = pw.oar(hit);
        obj = DoseObjectives.matRad_MaxDVH(oar.penalty, oar.doseGy, oar.pct);
        obj.robustness = oar.robustness;
        cst{r, 6} = {obj};
        fprintf('      OAR row %d (%s): Dmax{%g,%g%%} PEN=%g\n', r, nm, oar.doseGy, oar.pct, oar.penalty);
    end
end

% --- 3. Load STEPS active support mask ------------------------------------
supportFile = fullfile(optDir, ['sculpt_active_' opt.baseTag '.mat']);
assert(exist(supportFile, 'file') == 2, ...
    'Missing support mask: %s (run steps_polish_export.py first)', supportFile);
SS = load(supportFile, 'keep');
keep = logical(SS.keep(:));
fprintf('[3/6] STEPS active support: %d / %d spots (%.2f%%)\n', ...
    nnz(keep), numel(keep), 100*nnz(keep)/numel(keep));

% --- 4. Build 15-scenario dij on the support -------------------------------
fprintf('[4/6] Loading 15 scenario dij (restricted to active support)\n');
dij = dij_struct_template;
dij.physicalDose = cell(1, 15, 1);
for k = 1:15
    fprintf('      scenario %2d/15: %s ... ', k, scenNames{k});
    Sk = load(fullfile(dataDir, dijFiles{k}), 'dij');
    assert(size(Sk.dij, 2) == numel(keep), ...
        'Scenario %d: %d columns vs keep mask %d', k, size(Sk.dij, 2), numel(keep));
    dij.physicalDose{k} = Sk.dij(:, keep);
    fprintf('nnz=%d\n', nnz(dij.physicalDose{k}));
    clear Sk;
end
% filter per-bixel numeric fields (same policy as apply_ebest_support)
nBixel = numel(keep);
f = fieldnames(dij);
for i = 1:numel(f)
    v = dij.(f{i});
    if isnumeric(v) && isvector(v) && numel(v) == nBixel && ...
            ~strcmp(f{i}, 'totalNumOfBixels')
        dij.(f{i}) = v(keep);
    end
end
dij.totalNumOfBixels = nnz(keep);

% --- 5. pln + serial IPOPT --------------------------------------------------
fprintf('[5/6] Configuring pln (15-scenario worst-case IPOPT, serial)\n');
pln.multScen = matRad_Manual15Scenarios(ct);
pln.propStf.useRangeShifter = true;
pln.propStf.rangeShifterEqD = 40;
pln.propOpt.runDAO = 0;
pln.propSeq.runSequencing = 0;
pln.propOpt.quantityOpt = 'RBExDose';
pln.propOpt.optimizer = struct('name', 'IPOPT', ...
    'options', struct('max_cpu_time', opt.max_cpu_time, ...
                     'max_iter', opt.max_iter));

if opt.noPool
    pool = gcp('nocreate');
    if ~isempty(pool), delete(pool); end
    fprintf('      noPool: serial optimization (no Threads pool)\n');
else
    if isempty(gcp('nocreate'))
        parpool('Threads', 12);
    end
end

fprintf('[6/6] Running matRad_fluenceOptimization ...\n');
t0 = tic;
resultGUI = matRad_fluenceOptimization(dij, cst, pln);
fprintf('      Optimization done in %.1f s\n', toc(t0));
w_star = resultGUI.w;
fprintf('      w_star: length=%d, sum=%.4f, nonzero=%d\n', ...
    numel(w_star), sum(w_star), nnz(w_star));

for k = 1:15
    dij.physicalDose{k} = [];
end

% --- save -------------------------------------------------------------------
planFile = fullfile(optDir, ['plan_w_sculpt_polish_' opt.tag '.mat']);
save(planFile, 'w_star', 'keep', 'pln', 'cst', 'stf', ...
     'scenNames', 'dijFiles', '-v7.3');
fprintf('      Saved: %s\n', planFile);

evalRes.scenNames    = scenNames;
evalRes.dijFiles     = dijFiles;
evalRes.totalDose    = totalDose;
evalRes.Dp           = Dp;
evalRes.nFractions   = nFractions;
evalRes.nScen        = 15;
evalRes.patientName  = patientName;
evalRes.robustMode   = 'joint15_sculpt_polish';
evalRes.IPOPT_exit   = resultGUI.info.status;
evalRes.IPOPT_iter   = resultGUI.info.iter;
evalRes.method       = 'matRad IPOPT 15-scenario worst-case polish on the STEPS active spot support';
evalRes.ct           = ct;
evalRes.cst          = cst;
evalRes.stf          = stf;
evalRes.idxCTVrow    = idxCTV_row;
evalRes.keep         = keep;
save(fullfile(optDir, ['robust_eval_15scen_' opt.tag '.mat']), 'evalRes', '-v7');

fid = fopen(fullfile(optDir, ['optimization_summary_' opt.tag '.csv']), 'w');
fprintf(fid, 'Patient,%s\n', patientName);
fprintf(fid, 'RobustMode,joint15_sculpt_polish\n');
fprintf(fid, 'TotalDose_Gy,%.2f\n', totalDose);
fprintf(fid, 'IPOPT_exit,%s\n', resultGUI.info.status);
fprintf(fid, 'IPOPT_iter,%d\n', resultGUI.info.iter);
fprintf(fid, 'BixelsKept,%d\n', nnz(keep));
fprintf(fid, 'w_star_sum,%.4f\n', sum(w_star));
fclose(fid);

fprintf('\n=== steps_polish_ipopt (%s) DONE ===\n', patientName);
diary off;
end
