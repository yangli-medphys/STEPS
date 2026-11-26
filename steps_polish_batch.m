function steps_polish_batch(patientList, opt)
% steps_polish_batch — serial batch runner for steps_polish_ipopt.
%   Per-patient try/catch: a failed patient is logged and skipped, the
%   queue continues. No parallel pool (noPool is the default of
%   steps_polish_ipopt anyway).
%
%   Usage:
%     steps_polish_batch()                          - built-in 14-patient cohort
%     steps_polish_batch({'patient_13'})            - subset
%     steps_polish_batch(patientList, struct(...))  - custom options

if nargin < 2, opt = struct(); end
if nargin < 1 || isempty(patientList)
    patientList = {'patient_01','patient_02','patient_03','patient_04', ...
                   'patient_05','patient_06','patient_07','patient_08', ...
                   'patient_09','patient_10','patient_11','patient_12', ...
                   'patient_13','patient_14'};
end
if ischar(patientList), patientList = {patientList}; end

nPat = numel(patientList);
results = cell(nPat, 3);
fprintf('\n============================================================\n');
fprintf('  STEPS IPOPT polish batch: %d patients\n', nPat);
fprintf('  Time    : %s\n', datestr(now));
fprintf('============================================================\n');

for i = 1:nPat
    pn = patientList{i};
    t0 = tic;
    fprintf('\n### [%d/%d] STARTING %s (STEPS polish) ###\n', i, nPat, pn);
    try
        steps_polish_ipopt(pn, opt);
        results{i, 1} = pn; results{i, 2} = 'OK'; results{i, 3} = toc(t0);
        fprintf('### [%d/%d] %s DONE in %.0f s ###\n', i, nPat, pn, toc(t0));
    catch ME
        results{i, 1} = pn; results{i, 2} = ['FAIL: ' ME.message]; results{i, 3} = toc(t0);
        fprintf(2, '### [%d/%d] %s FAILED after %.0f s: %s ###\n', ...
            i, nPat, pn, toc(t0), ME.message);
    end
end

fprintf('\n============================================================\n');
fprintf('  Batch finished. Summary:\n');
for i = 1:nPat
    fprintf('    %-14s %s (%.0f s)\n', results{i,1}, results{i,2}, results{i,3});
end
fprintf('============================================================\n');
end
