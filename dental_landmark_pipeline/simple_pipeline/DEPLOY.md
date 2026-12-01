# Deploying the PointNet++ baseline API (Google Cloud Run)

> **Research and educational use only. Not for clinical diagnosis.**

A CPU-only HTTP API: upload an `.obj` jaw scan and get one FDI tooth label per vertex plus landmarks (mm).
It runs on Cloud Run, which starts the container only when a request arrives and **scales to zero when idle**.

```
you ──HTTPS──> Cloud Run (serve.py, 2 vCPU, max 1 instance)
                   │ reads seg.pt / lm.pt (read-only mount)
                   └── private Cloud Storage bucket
GitHub Actions ──(keyless OIDC)──> Artifact Registry (image) ──> Cloud Run deploy
```

**Privacy:** mesh contents are never logged (uvicorn access log is off; errors only report the exception type).
Each upload is written to a temporary folder and deleted as soon as inference finishes.

## Measured numbers

All numbers come from the stand-in checkpoints (3 training epochs). They measure **speed only**, not accuracy.

| What | Result | How it was measured |
|---|---|---|
| Inference, laptop CPU | 31.2 / 32.7 / 30.2 s | `python infer.py --device cpu`, scan `00OMSZGW_upper` (186,220 vertices, 21.3 MB). Intel 12th-gen (Family 6 Model 154), 14 torch threads |
| Inference, Docker, 2 CPU / 4 GB | 41.8 / 40.0 / 41.8 s (`inference_seconds`); 42.2 / 40.4 / 42.1 s wall | `docker run --cpus 2 --memory 4g`, same scan, `curl` to `/predict` |
| Container start to healthy | 2.7 s (74.2 s on the first start right after Docker Desktop launched) | `docker run` until `/health` returns 200; model load 0.23–0.29 s |
| Container memory | 309–332 MiB after inference | `docker stats --no-stream`. Peak during inference not captured |
| Image size | 1.61 GB on disk, 343 MB compressed | `docker images` |
| Where time goes | ~23 s of ~32 s is Stage-1 farthest-point sampling (numpy loop) | `python -m cProfile infer.py ...` |

Cloud Run cold start, cloud latency and cost per request: **not measured yet** (they need a live deployment).

## Run locally

```powershell
cd dental_landmark_pipeline\simple_pipeline
docker build -t dental-simple .
docker run -p 8080:8080 -v C:\Users\lotzi\fyp_runs\standin:/ckpt:ro dental-simple
```
Open http://localhost:8080/docs and try `POST /predict`. The checkpoint folder must hold `seg.pt` and `lm.pt`.

```powershell
curl.exe -F "file=@scan_upper.obj" -F "jaw=upper" http://localhost:8080/predict
```
Response: `{"jaw", "labels": [one FDI per vertex], "landmarks": [{"fdi","class","xyz"}], "inference_seconds", "disclaimer"}`.
Limits: 30 MB per upload; one scan at a time per instance.

## Deploy to Google Cloud (one-time setup)

1. **Account and project.** Create a Google Cloud account at https://console.cloud.google.com.
   Create a project; note its **Project ID**.
2. **Budget alert (do this before anything else).** See the budget steps below.
3. **Install the gcloud CLI:** https://cloud.google.com/sdk/docs/install. Then:
   ```powershell
   gcloud auth login
   ```
4. **Create everything** (registry, private bucket with weights, least-privilege service accounts, keyless GitHub auth):
   ```powershell
   cd dental_landmark_pipeline\simple_pipeline
   .\gcp_setup.ps1 -Project YOUR_PROJECT_ID -SegCkpt C:\Users\lotzi\fyp_runs\standin\seg.pt -LmCkpt C:\Users\lotzi\fyp_runs\standin\lm.pt
   ```
5. **Add the 6 repository variables** the script prints. They go under GitHub > Settings > Secrets and variables > Actions > **Variables**. They are IDs, not secrets.
6. **Deploy:** push a tag (`git tag simple-v0.1.0; git push origin simple-v0.1.0`), or use Actions > simple-api > Run workflow.
   The workflow runs the tests, builds the image, deploys and calls `/health`.
7. **Call it:**
   ```powershell
   gcloud run services describe dental-simple --region asia-southeast1 --format "value(status.url)"
   ```
   Then call `curl.exe -F "file=@scan_upper.obj" -F "jaw=upper" <URL>/predict`.

**Swapping in the fully trained model:** upload new `seg.pt` / `lm.pt` to the bucket with `gcloud storage cp`, then re-run the workflow.

### Budget alert steps
Do this first: a budget alert **emails you; it does not stop spending**.
1. Google Cloud console > **Billing** > **Budgets & alerts** > **Create budget**.
2. **Name:** `dental-demo`. **Time range:** Monthly. **Scope:** Projects > your project. Leave all services selected.
3. **Budget type:** Specified amount. **Target amount:** e.g. 5 (in your billing currency).
4. **Thresholds:** keep the defaults, 50%, 90% and 100% of **Actual** spend.
5. Keep "Email alerts to billing admins and users" ticked > **Finish**.

Free-tier amounts and prices are on https://cloud.google.com/run/pricing and https://cloud.google.com/artifact-registry/pricing.
They are not copied here because they change and have not been checked against a real bill.

### Cost safety built in
- `--min-instances 0`: nothing runs, and nothing bills for CPU, while idle.
- `--max-instances 1 --concurrency 1`: at most one container, one scan at a time. A flood of requests queues or gets rejected instead of scaling up the bill.
- Artifact Registry keeps only the 3 newest images.
- The endpoint is public (`--allow-unauthenticated`), so anyone with the URL can use your quota. The budget alert is the backstop. Tear down when you are not demoing.

## Deploy to Azure Container Apps (alternative)

Same image and API. Azure pulls the image from GitHub Container Registry (GHCR); the weights sit in a private Azure Files share.
- **Idle cost:** none. Scaled to zero there are no compute charges ([billing docs](https://learn.microsoft.com/en-us/azure/container-apps/billing)). Storing the ~14 MB of weights costs a tiny amount.
- **Limits:** 2 vCPU / 4 GiB is the maximum for a Consumption environment. Requests time out after **240 s**; inference measured ~41 s at 2 CPUs.
- **Upload size:** no documented limit; test the 21 MB scan after deploying.

1. **Budget first:** Azure portal > **Cost Management** > **Budgets** > **Add**. Set a monthly amount (e.g. 5), with alerts at 50/90/100% to your email.
2. **Install the Azure CLI:** https://learn.microsoft.com/cli/azure/install-azure-cli. Then:
   ```powershell
   az login
   ```
3. **Publish the image:** push a tag (`git tag simple-v0.1.0; git push origin simple-v0.1.0`). The `publish-ghcr` job pushes `ghcr.io/<owner>/dental-simple:simple-v0.1.0`.
   Then on GitHub: your profile > **Packages** > dental-simple > Package settings > **Change visibility > Public**.
   The image holds code only, no weights.
4. **Create everything and deploy** (resource group, private file share with weights, environment with log storage off, app scaling 0 to 1):
   ```powershell
   cd dental_landmark_pipeline\simple_pipeline
   .\azure_setup.ps1 -SegCkpt C:\Users\lotzi\fyp_runs\standin\seg.pt -LmCkpt C:\Users\lotzi\fyp_runs\standin\lm.pt -Image ghcr.io/<owner>/dental-simple:simple-v0.1.0
   ```
   It prints the live URL. Try `<URL>/health`, then `<URL>/docs`.
5. **Update later:** `az containerapp update -n dental-simple -g dental-rg --image ghcr.io/<owner>/dental-simple:<new-tag>`.
   For new weights, re-run step 4 with the new `.pt` files.
6. **Tear down (one command):** `az group delete -n dental-rg --yes`.

Note: the setup script passes the storage key on the command line, so it is briefly visible in the local process list. Run it only on your own machine.

## Tear down Google Cloud (one command)

```powershell
.\gcp_teardown.ps1 -Project YOUR_PROJECT_ID
```
This deletes the service, images, bucket, service accounts and GitHub trust, then lists what is left (should be nothing).
The most thorough option: `gcloud projects delete YOUR_PROJECT_ID`.
