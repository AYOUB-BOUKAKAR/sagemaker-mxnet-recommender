# Deploiement sur Amazon SageMaker (procedure documentee, NON EXECUTEE)

Statut : l'inscription AWS n'a pas pu etre finalisee (paiement refuse a la creation du compte).
Le deploiement a donc ete **simule en local** avec le meme contrat (`python aws/simulate_sagemaker.py`).
Les commandes ci-dessous sont la procedure prevue ; elles n'ont **pas** ete testees sur un vrai compte.

Architecture : S3 (model.tar.gz) -> ECR (image reco-serve) -> SageMaker Model -> Endpoint Config (serverless) -> Endpoint -> CloudWatch Logs.
Contrat du conteneur : lance avec `serve`, GET /ping, POST /invocations, port 8080, modele dans /opt/ml/model.

## 0. Variables
```powershell
$R = "eu-west-1"
$A = aws sts get-caller-identity --query Account --output text
$B = "reco-mxnet-$A"
$IMG = "$A.dkr.ecr.$R.amazonaws.com/reco-serve:latest"
```

## 1. Budget d'alerte (console : Billing > Budgets, par ex. 5 USD)

## 2. S3
```powershell
aws s3 mb s3://$B --region $R
aws s3 cp model.tar.gz s3://$B/model/model.tar.gz
```

## 3. Role IAM minimal pour SageMaker
```powershell
(Get-Content aws\policy.json -Raw) -replace '<ACCOUNT_ID>',$A -replace '<BUCKET>',$B | Set-Content -Encoding ascii "$env:TEMP\policy.json"
aws iam create-role --role-name reco-sagemaker-role --assume-role-policy-document file://aws/trust.json
aws iam put-role-policy --role-name reco-sagemaker-role --policy-name reco-min --policy-document file://$env:TEMP/policy.json
```
(attendre ~10 s avant la suite : propagation IAM)

## 4. Image dans ECR
```powershell
docker build --provenance=false -f Dockerfile.serve -t reco-serve .
aws ecr create-repository --repository-name reco-serve --region $R
aws ecr get-login-password --region $R | docker login --username AWS --password-stdin "$A.dkr.ecr.$R.amazonaws.com"
docker tag reco-serve:latest $IMG
docker push $IMG
```
Note : `--provenance=false` evite un manifest que SageMaker peut refuser. L'image doit etre linux/amd64.

## 5. Modele, configuration, endpoint serverless
```powershell
aws sagemaker create-model --region $R --model-name reco-model --execution-role-arn "arn:aws:iam::${A}:role/reco-sagemaker-role" --primary-container "Image=$IMG,ModelDataUrl=s3://$B/model/model.tar.gz"
aws sagemaker create-endpoint-config --region $R --endpoint-config-name reco-cfg --production-variants file://aws/endpoint-variants.json
aws sagemaker create-endpoint --region $R --endpoint-name reco-endpoint --endpoint-config-name reco-cfg
aws sagemaker wait endpoint-in-service --region $R --endpoint-name reco-endpoint
```

## 6. Test
```powershell
aws sagemaker-runtime invoke-endpoint --region $R --endpoint-name reco-endpoint --content-type application/json --body fileb://aws/payload.json out.json
Get-Content out.json
```
Logs : CloudWatch, groupe `/aws/sagemaker/Endpoints/reco-endpoint`.

## 7. Nettoyage (obligatoire apres la demo)
```powershell
aws sagemaker delete-endpoint --region $R --endpoint-name reco-endpoint
aws sagemaker delete-endpoint-config --region $R --endpoint-config-name reco-cfg
aws sagemaker delete-model --region $R --model-name reco-model
aws ecr delete-repository --region $R --repository-name reco-serve --force
aws s3 rb s3://$B --force
aws iam delete-role-policy --role-name reco-sagemaker-role --policy-name reco-min
aws iam delete-role --role-name reco-sagemaker-role
```

## Points d'attention (risques identifies, non verifies)
- Demarrage a froid en serverless : la premiere requete est plus lente (chargement MXNet + modeles).
- Memoire serverless fixee a 2048 Mo (valeurs possibles : 1024 a 6144 par pas de 1024).
- Le SDK Python SageMaker v3 ne gere pas MXNet : on utilise la CLI / boto3 avec notre propre image.
- Aucun identifiant ni ID de compte n'est ecrit dans le depot (le fichier de politique est rendu dans %TEMP%).
