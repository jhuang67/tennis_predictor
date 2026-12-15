# Deploying to AWS

Status: **written, not yet run.** Nothing here has been deployed or tested against a real AWS
account. Docker was not available on the development machine, so the image build is also unverified.

## Architecture

```
GitHub push to main
  -> CI workflow: lint + tests
  -> Deploy workflow: docker build (downloads data + trains model inside the build)
       -> push image to ECR (image registry)
       -> new ECS task definition -> ECS Fargate service (runs the container)
Users -> Application Load Balancer (HTTPS) -> Fargate task(s) on port 8000
```

Why Fargate: the API needs ~700 MB of memory and a few seconds to start; Fargate runs a
container without managing servers. Lambda is a poor fit for a ~700 MB in-memory dataset
loaded at startup (cold starts).

## One-time setup (AWS console or CLI)

1. **ECR repository** `tennis-predictor`.
2. **ECS cluster** `tennis-predictor` (Fargate).
3. **CloudWatch log group** `/ecs/tennis-predictor`.
4. **Task execution role** `ecsTaskExecutionRole` (lets ECS pull from ECR and write logs);
   put its ARN in `deploy/task-definition.json`.
5. **ECS service** `tennis-predictor`: 1 task, behind an Application Load Balancer with a
   target group health check on `/health`, HTTPS listener with an ACM certificate.
6. **GitHub OIDC role** that GitHub Actions can assume (no long-lived AWS keys), allowed to
   push to ECR and update the ECS service. Save its ARN as the repo secret `AWS_DEPLOY_ROLE_ARN`.

## Sizing

Measured locally: ~660 MB peak memory, ~2 s startup, ~50 ms per prediction.
Task definition: 0.5 vCPU, 2 GB memory.

## Open items

- Rate limiting / API keys for a public endpoint.
- Costs: an ALB plus one Fargate task runs continuously (roughly tens of USD per month).
- Retraining schedule: the data source is a frozen archive (ends 2026-06), so new matches need
  a new data source before retraining is useful.
