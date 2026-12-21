# Baltimore full Test 1, UE first, unattended chain
# UE here is the full Test 1 UE job, guidance plus preference reaction,
# not calibration mode. GEH runs right after it and is saved for review,
# but the chain does not stop for a human GEH decision.
$ErrorActionPreference = "Stop"
$common = @("--network","baltimore","--data-dir","baltimore_files\network","--dist-dir","baltimore_files\demand","--choice-sets-dir","baltimore_files\choice_sets","--agents","600000","--ee-agents","123794","--warmup-agents","676555","--warmup-enroute-only","--warmup-buffer-min","15","--seed","42","--tests","1","--results-dir","results_t1_seed42_600k_v3","--profile-resources","--emissions")
function Run-Step($name, $cmd) {
  Write-Host "=== $name $(Get-Date) ==="
  & $cmd
  if ($LASTEXITCODE -ne 0) { throw "$name failed with exit code $LASTEXITCODE; chain stopped" }
}
Run-Step "1 UE guidance plus reaction" { python wholerunner_baltimore\wholerunner.py @common --only-jobs t1-ue }
Run-Step "2 GEH" { python baltimore\geh_calibration.py --aadt baltimore_data\aadt_baltimore_metro.csv --atr baltimore_data\atr_2019_hourly_profiles.csv --links baltimore_files\network\input_link.csv --nodes baltimore_files\network\input_node.csv --linkmoe results_t1_seed42_600k_v3\test1\ue\predicted_LinkMOE.csv --out baltimore_data\geh_600k_ee_v3 }
Run-Step "3 Proposed RT1 RT10" { python wholerunner_baltimore\wholerunner.py @common --only-jobs "t1-proposed,t1-rt1,t1-rt10" }
Write-Host "=== Test 1 chain complete $(Get-Date) ==="
