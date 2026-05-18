# Terraform — AWS infrastructure

This directory provisions the AWS infrastructure described in
[`docs/architecture.md`](../docs/architecture.md):

- 1 VPC with 1 public subnet in `eu-west-1`
- 2 EC2 `t2.micro` instances (free-tier eligible)
- 2 Elastic IPs
- 2 Security Groups (SSH / Grafana restricted to operator CIDR, metrics VPC-internal)
- 1 SSM Parameter Store secure string (Grafana admin password)
- 1 IAM role + instance profile (scoped to read the one SSM parameter)

**Estimated running cost:** $0/month while inside free-tier limits
(750 hr/month per `t2.micro`, 30 GB EBS, 15 GB egress). The two
instances together consume your entire 750-hour free-tier budget if
both run continuously for a month; plan to `destroy` when not in use.

## Prerequisites

- [Terraform >= 1.5](https://developer.hashicorp.com/terraform/install)
- AWS CLI configured with credentials (`aws configure`)
- An SSH keypair you own

## First-time setup

### 1. Generate an SSH keypair (if you don't already have one)

```bash
ssh-keygen -t ed25519 -f ~/.ssh/ai-firewall-key -C "ai-firewall-thesis"
```

This creates `~/.ssh/ai-firewall-key` (private) and
`~/.ssh/ai-firewall-key.pub` (public).

### 2. Prepare your `terraform.tfvars`

```bash
cp terraform.tfvars.example terraform.tfvars
```

Edit `terraform.tfvars`:

- Set `operator_cidr` to your current IP (find it: `curl https://checkip.amazonaws.com`)
  followed by `/32`. **Never use `0.0.0.0/0`.** The configuration rejects it.
- Paste the **contents** (not the path) of `~/.ssh/ai-firewall-key.pub` into
  `operator_ssh_public_key`.

### 3. Apply

```bash
terraform init
terraform validate
terraform plan -out thesis.plan
terraform apply thesis.plan
```

After ~2 minutes, Terraform prints the outputs (IPs, SSH commands,
Grafana URL).

### 4. Retrieve the Grafana admin password

```bash
aws ssm get-parameter \
  --name /ai-firewall/grafana/admin-password \
  --with-decryption \
  --query Parameter.Value \
  --output text
```

### 5. Verify cloud-init completed

Each instance writes a readiness marker to `/var/log/cloud-init-output.log`:

```bash
ssh -i ~/.ssh/ai-firewall-key ubuntu@<firewall-ip> \
  "grep 'cloud-init-firewall-ready' /var/log/cloud-init-output.log"

ssh -i ~/.ssh/ai-firewall-key ubuntu@<observability-ip> \
  "grep 'cloud-init-observability-ready' /var/log/cloud-init-output.log"
```

If nothing matches, the script is still running or failed — check the
tail of `/var/log/cloud-init-output.log` for the error.

## Deploying the firewall application

Terraform only provisions infrastructure. The firewall container image
is deployed separately (by design, so the infra layer doesn't drift
every time application code changes).

After `terraform apply`, SSH to the firewall instance and:

```bash
ssh -i ~/.ssh/ai-firewall-key ubuntu@<firewall-ip>
cd /opt/ai-firewall
# Clone or copy your repo here, then:
docker compose up -d
```

For the thesis this manual deploy is the intended flow (per design
decision — no auto-deploy from CI).

## Teardown

```bash
terraform destroy
```

Destroys all resources in reverse order. Safe to run at any point;
idempotent.

## Re-provisioning

`user_data_replace_on_change = true` means editing either
`user-data/firewall.sh` or `user-data/observability.sh` triggers a
**replacement** of the instance on the next apply. This is intentional:
cloud-init is effectively write-once, so a replacement is the only
clean way to re-run it.

If you want to iterate on cloud-init faster, use `terraform taint` to
mark just one instance for replacement:

```bash
terraform taint aws_instance.firewall
terraform apply
```

## Security notes

- `.tfstate` is never committed — `.gitignore` excludes it. For team
  use in production, configure the S3 backend commented out at the
  top of `main.tf`.
- `terraform.tfvars` is also gitignored (contains your public key and
  IP — not secrets, but environmental specifics).
- Validation in `variables.tf` rejects `operator_cidr = 0.0.0.0/0` —
  this is a deliberate guardrail to prevent an accidental
  open-to-internet SSH port.
- IMDSv2 is enforced on both instances (`http_tokens = "required"`).
- EBS is encrypted with the AWS-managed `aws/ebs` KMS key.
- Both security groups have narrow ingress lists; see `main.tf` for
  the complete rule set, with each rule annotated for its purpose.

## What's NOT in this setup (and why)

The [risk register](../docs/risk-register.md) lists seven formally
accepted risks (A-01 through A-07). The most relevant ones here:

- **No NAT Gateway** — instances are in a public subnet. In production,
  they would be in a private subnet with a NAT Gateway ($32/month).
- **No ALB / WAF** — direct instance exposure. In production, AWS WAF
  would front-edge. Security groups provide the only network boundary
  protection at this scope.
- **No CloudWatch Logs aggregation** — structured logs write to
  instance stdout only. `docs/architecture.md` describes the
  CloudWatch subscription-filter pattern that would be added.

These trade-offs are **documented deliberately for the thesis** rather
than glossed over. A thesis that acknowledges production gaps is
stronger than one that pretends the demo equals production.
