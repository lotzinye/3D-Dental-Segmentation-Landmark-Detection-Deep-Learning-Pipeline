# Deletes everything gcp_setup.ps1 and the deploy workflow created. Irreversible.
#   .\gcp_teardown.ps1 -Project my-project-id
# Even simpler and more thorough: gcloud projects delete my-project-id
param([Parameter(Mandatory)][string]$Project, [string]$Region = "asia-southeast1")

gcloud config set project $Project
gcloud run services delete dental-simple --region $Region --quiet
gcloud artifacts repositories delete dental --location $Region --quiet
gcloud storage rm --recursive "gs://$Project-dental-weights"
gcloud iam workload-identity-pools delete github --location global --quiet
gcloud iam service-accounts delete "dental-run@$Project.iam.gserviceaccount.com" --quiet
gcloud iam service-accounts delete "dental-deploy@$Project.iam.gserviceaccount.com" --quiet

""
"Left running (should be empty):"
gcloud run services list --region $Region
gcloud artifacts repositories list --location $Region
gcloud storage buckets list --filter "name:$Project-dental-weights"
