# Deploy the PointNet++ baseline API to Azure Container Apps (scale to zero). Safe to re-run.
# Run from simple_pipeline/ after `az login`.
#   .\azure_setup.ps1 -SegCkpt C:\...\seg.pt -LmCkpt C:\...\lm.pt -Image ghcr.io/<owner>/dental-simple:simple-v0.1.0
# Image: published to GitHub Container Registry by the simple-api workflow (public package, no weights inside).
# Weights: private Azure Files share, mounted read-only at /ckpt.
# Everything lives in one resource group, so teardown is `az group delete`.
param(
    [Parameter(Mandatory)][string]$SegCkpt,
    [Parameter(Mandatory)][string]$LmCkpt,
    [Parameter(Mandatory)][string]$Image,
    [string]$Location = "southeastasia",
    [string]$Group = "dental-rg"
)
# Not "Stop": az writes warnings to stderr, which PowerShell 5.1 would treat as fatal. Failures are caught via $LASTEXITCODE.
$ErrorActionPreference = "Continue"
function Invoke-Az { az @args; if ($LASTEXITCODE) { throw "az $args failed" } }

$Sub     = (az account show --query id -o tsv)
$Storage = "dental" + $Sub.Replace("-", "").Substring(0, 12)   # globally unique, lowercase, <= 24 chars
$Env     = "dental-env"
$App     = "dental-simple"

Invoke-Az extension add --name containerapp --upgrade --only-show-errors
Invoke-Az provider register --namespace Microsoft.App --wait
Invoke-Az provider register --namespace Microsoft.Storage --wait
Invoke-Az group create --name $Group --location $Location --output none

# Private file share holding seg.pt / lm.pt (pay per GB stored; no fixed fee)
Invoke-Az storage account create --name $Storage --resource-group $Group --location $Location `
    --sku Standard_LRS --kind StorageV2 --allow-blob-public-access false --min-tls-version TLS1_2 --output none
$Key = az storage account keys list --account-name $Storage --resource-group $Group --query "[0].value" -o tsv
Invoke-Az storage share-rm create --storage-account $Storage --resource-group $Group --name weights --quota 1 --output none
foreach ($pair in @(@($SegCkpt, "seg.pt"), @($LmCkpt, "lm.pt"))) {
    Invoke-Az storage file upload --account-name $Storage --account-key $Key --share-name weights `
        --source $pair[0] --path $pair[1] --output none
}

# Consumption environment (no fixed fee), no Log Analytics workspace so nothing is ingested or billed for logs
az containerapp env show --name $Env --resource-group $Group --output none 2>$null
if ($LASTEXITCODE) {
    Invoke-Az containerapp env create --name $Env --resource-group $Group --location $Location `
        --logs-destination none --output none
}
Invoke-Az containerapp env storage set --name $Env --resource-group $Group --storage-name weights `
    --azure-file-account-name $Storage --azure-file-account-key $Key --azure-file-share-name weights `
    --access-mode ReadOnly --output none

# App definition: 2 vCPU / 4 GiB, 0..1 replicas, weights mounted at /ckpt
$EnvId = az containerapp env show --name $Env --resource-group $Group --query id -o tsv
$Yaml = @"
location: $Location
properties:
  managedEnvironmentId: $EnvId
  configuration:
    ingress:
      external: true
      targetPort: 8080
      transport: auto
  template:
    containers:
      - name: $App
        image: $Image
        resources:
          cpu: 2.0
          memory: 4Gi
        env:
          - name: CKPT_DIR
            value: /ckpt
        volumeMounts:
          - volumeName: weights
            mountPath: /ckpt
    scale:
      minReplicas: 0
      maxReplicas: 1
      rules:
        - name: one-scan-at-a-time
          http:
            metadata:
              concurrentRequests: "1"
    volumes:
      - name: weights
        storageType: AzureFile
        storageName: weights
"@
$YamlPath = Join-Path $env:TEMP "dental-simple-app.yaml"
[IO.File]::WriteAllText($YamlPath, $Yaml)  # no BOM (PowerShell 5.1 utf8 adds one)
az containerapp show --name $App --resource-group $Group --output none 2>$null
if ($LASTEXITCODE) { Invoke-Az containerapp create --name $App --resource-group $Group --yaml $YamlPath --output none }
else              { Invoke-Az containerapp update --name $App --resource-group $Group --yaml $YamlPath --output none }

$Fqdn = az containerapp show --name $App --resource-group $Group --query properties.configuration.ingress.fqdn -o tsv
""
"Live at: https://$Fqdn  (try https://$Fqdn/health and https://$Fqdn/docs)"
"New image later:  az containerapp update -n $App -g $Group --image ghcr.io/<owner>/dental-simple:<tag>"
"Tear down:        az group delete -n $Group --yes"
