# Deploiement sur Amazon SageMaker (execute le 2 decembre 2026)

Resultat : endpoint serverless `reco-endpoint` en `InService` (region eu-north-1), image personnalisee MXNet depuis ECR, modele depuis S3. Les reponses sont identiques a la simulation locale (`python aws/simulate_sagemaker.py`).

Architecture : S3 (model.tar.gz) -> ECR (image reco-serve) -> SageMaker Model -> Endpoint Config (serverless, 2048 Mo, concurrence 2) -> Endpoint -> CloudWatch Logs.
Contrat du conteneur : lance avec `serve`, GET /ping, POST /invocations, port 8080, modele dans /opt/ml/model.

Acces : utilisateur IAM `reco-deploy` limite aux ressources `reco-*` (S3, ECR, SageMaker, role `reco-sagemaker-role`, logs), profil AWS CLI `reco`. Aucune cle dans le depot.

## 0. Variables (PowerShell)
```powershell
$env:AWS_PROFILE = "reco"
$R = "eu-north-1"
$A = aws sts get-caller-identity --query Account --output text
$B = "reco-mxnet-$A"
$IMG = "$A.dkr.ecr.$R.amazonaws.com/reco-serve:latest"
```

## 1. S3
```powershell
aws s3 mb s3://$B --region $R
aws s3 cp model.tar.gz s3://$B/model/model.tar.gz --region $R
```

## 2. Role IAM minimal pour SageMaker
```powershell
$P = "$env:TEMP\policy.json"
(Get-Content aws\policy.json -Raw) -replace '<ACCOUNT_ID>',$A -replace '<BUCKET>',$B -replace 'eu-west-1',$R | Set-Content -Encoding ascii $P
$P = $P -replace '\\','/'
aws iam create-role --role-name reco-sagemaker-role --assume-role-policy-document file://aws/trust.json
aws iam put-role-policy --role-name reco-sagemaker-role --policy-name reco-min --policy-document file://$P
Remove-Item "$env:TEMP\policy.json"
```

## 3. Image dans ECR
```powershell
docker build --provenance=false -f Dockerfile.serve -t reco-serve .
aws ecr create-repository --repository-name reco-serve --region $R
aws ecr get-login-password --region $R | docker login --username AWS --password-stdin "$A.dkr.ecr.$R.amazonaws.com"
docker tag reco-serve:latest $IMG
docker push $IMG
```

## 4. Modele, configuration, endpoint serverless
```powershell
aws sagemaker create-model --region $R --model-name reco-model --execution-role-arn "arn:aws:iam::${A}:role/reco-sagemaker-role" --primary-container "Image=$IMG,ModelDataUrl=s3://$B/model/model.tar.gz"
aws sagemaker create-endpoint-config --region $R --endpoint-config-name reco-cfg --production-variants file://aws/endpoint-variants.json
aws sagemaker create-endpoint --region $R --endpoint-name reco-endpoint --endpoint-config-name reco-cfg
aws sagemaker wait endpoint-in-service --region $R --endpoint-name reco-endpoint
```

## 5. Test
```powershell
aws sagemaker-runtime invoke-endpoint --region $R --endpoint-name reco-endpoint --content-type application/json --body fileb://aws/payload.json out.json
Get-Content out.json
```
Logs : CloudWatch, groupe `/aws/sagemaker/Endpoints/reco-endpoint`.

## 6. Nettoyage (apres la soutenance)
```powershell
aws sagemaker delete-endpoint --region $R --endpoint-name reco-endpoint
aws sagemaker delete-endpoint-config --region $R --endpoint-config-name reco-cfg
aws sagemaker delete-model --region $R --model-name reco-model
aws ecr delete-repository --region $R --repository-name reco-serve --force
aws s3 rb s3://$B --force
aws iam delete-role-policy --role-name reco-sagemaker-role --policy-name reco-min
aws iam delete-role --role-name reco-sagemaker-role
```
Puis, dans la console : supprimer la cle d'acces, l'utilisateur `reco-deploy` et sa politique.

## Journal d'execution
- CloudShell est reste indisponible (verification du compte AWS en cours). Le deploiement a ete fait depuis la CLI locale avec un utilisateur IAM limite.
- Le `docker push` vers ECR a subi des coupures reseau (timeout) ; relance sur un autre reseau, les couches deja envoyees ont ete reprises.
- `create-model` a d'abord refuse l'image (manifest OCI non supporte) puis a accepte la meme image a la relance ; la cause n'est pas elucidee. L'endpoint a demarre normalement. Si le probleme revenait, construire l'image au format Docker (`docker buildx build --output type=image,oci-mediatypes=false`) ou desactiver le stockage containerd de Docker Desktop.
- Les reponses de l'endpoint (recommend, predict, utilisateur inconnu) sont identiques a celles de l'API locale.
- Latence mesuree depuis un PC au Maroc via l'AWS CLI (20 appels) : 805 a 891 ms, mediane environ 837 ms ; cette mesure inclut le demarrage de la CLI et le reseau, elle ne represente pas la latence du modele (voir CloudWatch ModelLatency). Demarrage a froid (1 appel apres environ 5 min d'inactivite) : 6480 ms ; appel suivant a chaud : 940 ms. Surcout du demarrage a froid : environ 5,5 s (chargement du conteneur et du modele).

