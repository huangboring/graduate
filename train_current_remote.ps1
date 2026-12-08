param(
    [string]$Python = 'D:\Ray\venvs\graduate-research\Scripts\python.exe',
    [string]$Sequence = 'data/EgoHumans/01_tagging/001_tagging',
    [string]$Prepared = 'data/prepared/tagging001_triangulated_annotated',
    [string]$TestPrepared = 'data/prepared/tagging001_transfer_34',
    [string]$Root = 'runs/tagging001_vsas_v1',
    [string]$From = '',
    [string]$SplitConfig = '',
    [string]$ModelCache = 'data/prepared/tagging001_v2/model_cache',
    [string[]]$TrainSources = @('aria03','aria04','cam01','cam02'),
    [ValidateRange(1,10000)][int]$Epochs = 100,
    [ValidateRange(1,10000)][int]$AdapterEpochs = 16,
    [ValidateRange(1,10000)][int]$LabelStride = 8,
    [ValidateRange(1,256)][int]$BatchSize = 16,
    [ValidateRange(0.001,100000)][double]$TauMm = 10,
    [switch]$Transfer,
    [switch]$SkipTransfer,
    [switch]$Video
)
$ErrorActionPreference = 'Stop'
function Invoke-Python {
    & $Python @args
    if ($LASTEXITCODE -ne 0) { throw "Python exited with status $LASTEXITCODE" }
}
Push-Location $PSScriptRoot
try {
    if (!(Test-Path -LiteralPath $Python)) { throw "Python missing: $Python" }
    if ($SplitConfig -and !(Test-Path -LiteralPath $SplitConfig)) { throw "Split config missing: $SplitConfig" }
    if (!$SplitConfig -and !(Test-Path -LiteralPath (Join-Path $Prepared 'manifest.json'))) {
        throw "Prepared input missing: $Prepared"
    }
    $tauText = $TauMm.ToString('R',[System.Globalization.CultureInfo]::InvariantCulture)
    $common = @('-m','observer_selection.fit_triangulated','--sequence',$Sequence,
        '--prepared',$Prepared,'--device','cuda','--batch-size',"$BatchSize",'--tau-mm',$tauText)
    if ($SplitConfig) { $common += @('--split-config',$SplitConfig) }
    $common += @('--sources') + $TrainSources
    # No run files are written by preflight. Fail here on model/dependency/calibration errors.
    $probe = $common + @('--stage','adapter','--output',$Root,'--check-only','--no-video')
    Invoke-Python @probe
    $base = if ($From) { $From } else { Join-Path $Root 'adapter' }
    if (!$From) {
        $fit = $common + @('--stage','adapter','--output',$base,'--epochs',"$AdapterEpochs",'--no-video')
        if (Test-Path -LiteralPath (Join-Path $base 'experiment.json')) { $fit += '--resume' }
        Invoke-Python @fit
        if (Test-Path -LiteralPath (Join-Path $base 'best.pt')) { $base = Join-Path $base 'best.pt' }
    }
    $run = Join-Path $Root 'vsas'
    $fit = $common + @('--stage','selector','--output',$run,'--adapter-from',$base,
        '--epochs',"$Epochs",'--save-every','25','--label-stride',"$LabelStride")
    if (!$Video) { $fit += '--no-video' }
    if (Test-Path -LiteralPath (Join-Path $run 'experiment.json')) { $fit += '--resume' }
    Invoke-Python @fit
    if ($Transfer -and !$SkipTransfer) {
        $testSources = @('aria03','aria04','cam03','cam04')
        if (!(Test-Path -LiteralPath (Join-Path $TestPrepared 'preparation_complete.json'))) {
            $prep = @('-m','observer_selection','prepare-raw','--sequence',$Sequence,'--output',$TestPrepared,
                '--target','aria01','--requester','aria02','--device','cuda','--annotation-boxes','--sources') + $testSources
            if (Test-Path -LiteralPath $ModelCache) { $prep += @('--model-cache',$ModelCache) }
            if (Test-Path -LiteralPath (Join-Path $TestPrepared 'preparation_run.json')) { $prep += '--resume' }
            Invoke-Python @prep
        }
        $milestones = @(@(50,100) | Where-Object {$_ -le $Epochs}) + @($Epochs) | Sort-Object -Unique
        foreach ($epoch in $milestones) {
            $milestone = Join-Path $run ('epoch_{0:d4}' -f $epoch)
            $out = Join-Path $milestone 'transfer34'
            if (Test-Path -LiteralPath (Join-Path $out 'camera_transfer.json')) { continue }
            Invoke-Python -m observer_selection.fit_triangulated --prepared $TestPrepared --sequence $Sequence `
                --output $out --device cuda --evaluate-from $milestone --no-video --batch-size $BatchSize `
                --sources @testSources
        }
    }
    Invoke-Python -m observer_selection.scorer_report --root $Root
    Write-Host "Results: $Root/comparison.png ; $run/metrics.json ; $run/predictions.npz"
}
finally { Pop-Location }
