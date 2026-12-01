# One-time Google Cloud setup for the PointNet++ baseline API. Safe to re-run.
# Run from simple_pipeline/ after `gcloud auth login`.
#   .\gcp_setup.ps1 -Project my-project-id -SegCkpt C:\...\seg.pt -LmCkpt C:\...\lm.pt
# Creates: Artifact Registry repo, private weights bucket, two service accounts (runtime + deployer),
# and keyless GitHub Actions auth (Workload Identity Federation). No keys are created or downloaded.
param(
    [Parameter(Mandatory)][string]$Project,
    [Parameter(Mandatory)][string]$SegCkpt,
    [Parameter(Mandatory)][string]$LmCkpt,
    [string]$Region = "asia-southeast1",
    [string]$GitHubRepo = "lotzinye/3D-Dental-Segmentation-Landmark-Detection-Deep-Learning-Pipeline"
)
# Not "Stop": gcloud writes progress to stderr, which PowerShell 5.1 would treat as fatal. Failures are caught via $LASTEXITCODE.
$ErrorActionPreference = "Continue"
function Invoke-Gcloud { gcloud @args; if ($LASTEXITCODE) { throw "gcloud $args failed" } }
function Invoke-GcloudIfMissing([string[]]$Check, [string[]]$Create) {
    gcloud @Check 2>$null | Out-Null
    if ($LASTEXITCODE) { Invoke-Gcloud @Create }
}

$Bucket   = "$Project-dental-weights"
$RunSA    = "dental-run@$Project.iam.gserviceaccount.com"
$DeploySA = "dental-deploy@$Project.iam.gserviceaccount.com"
$Number   = gcloud projects describe $Project --format "value(projectNumber)"

Invoke-Gcloud config set project $Project
Invoke-Gcloud services enable run.googleapis.com artifactregistry.googleapis.com storage.googleapis.com iamcredentials.googleapis.com sts.googleapis.com

# Image registry; keep only the 3 newest images so storage stays near $0
Invoke-GcloudIfMissing @("artifacts","repositories","describe","dental","--location",$Region) `
    @("artifacts","repositories","create","dental","--repository-format","docker","--location",$Region)
[IO.File]::WriteAllText("$env:TEMP\ar-cleanup.json", '[{"name":"keep-3","action":{"type":"Keep"},"mostRecentVersions":{"keepCount":3}},{"name":"delete-rest","action":{"type":"Delete"},"condition":{"tagState":"any"}}]')  # no BOM: gcloud rejects it
Invoke-Gcloud artifacts repositories set-cleanup-policies dental --location $Region --policy "$env:TEMP\ar-cleanup.json" --no-dry-run

# Private weights bucket (never public), mounted read-only into the container at /ckpt
Invoke-GcloudIfMissing @("storage","buckets","describe","gs://$Bucket") `
    @("storage","buckets","create","gs://$Bucket","--location",$Region,"--uniform-bucket-level-access","--public-access-prevention")
Invoke-Gcloud storage cp $SegCkpt "gs://$Bucket/seg.pt"
Invoke-Gcloud storage cp $LmCkpt "gs://$Bucket/lm.pt"

# Runtime identity: can only read the weights bucket
Invoke-GcloudIfMissing @("iam","service-accounts","describe",$RunSA) @("iam","service-accounts","create","dental-run")
Invoke-Gcloud storage buckets add-iam-policy-binding "gs://$Bucket" --member "serviceAccount:$RunSA" --role roles/storage.objectViewer

# Deployer identity (used by GitHub Actions): push images, deploy Cloud Run, act as the runtime SA
Invoke-GcloudIfMissing @("iam","service-accounts","describe",$DeploySA) @("iam","service-accounts","create","dental-deploy")
foreach ($role in "roles/run.admin", "roles/artifactregistry.writer") {
    Invoke-Gcloud projects add-iam-policy-binding $Project --member "serviceAccount:$DeploySA" --role $role --condition=None
}
Invoke-Gcloud iam service-accounts add-iam-policy-binding $RunSA --member "serviceAccount:$DeploySA" --role roles/iam.serviceAccountUser

# Keyless GitHub -> Google auth, restricted to this one repository
Invoke-GcloudIfMissing @("iam","workload-identity-pools","describe","github","--location","global") `
    @("iam","workload-identity-pools","create","github","--location","global")
Invoke-GcloudIfMissing @("iam","workload-identity-pools","providers","describe","github","--workload-identity-pool","github","--location","global") `
    @("iam","workload-identity-pools","providers","create-oidc","github","--workload-identity-pool","github","--location","global",
      "--issuer-uri","https://token.actions.githubusercontent.com",
      "--attribute-mapping","google.subject=assertion.sub,attribute.repository=assertion.repository",
      "--attribute-condition","assertion.repository == '$GitHubRepo'")
Invoke-Gcloud iam service-accounts add-iam-policy-binding $DeploySA --role roles/iam.workloadIdentityUser `
    --member "principalSet://iam.googleapis.com/projects/$Number/locations/global/workloadIdentityPools/github/attribute.repository/$GitHubRepo"

""
"Done. Add these as GitHub repository VARIABLES (Settings > Secrets and variables > Actions > Variables):"
"  GCP_PROJECT          = $Project"
"  GCP_REGION           = $Region"
"  GCP_WIF_PROVIDER     = projects/$Number/locations/global/workloadIdentityPools/github/providers/github"
"  GCP_DEPLOY_SA        = $DeploySA"
"  GCP_RUN_SA           = $RunSA"
"  GCP_WEIGHTS_BUCKET   = $Bucket"
