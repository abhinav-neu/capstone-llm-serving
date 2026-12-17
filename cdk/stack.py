"""INFO7375 capstone: LLM serving stack ("Design Claude" core).

Architecture:
  Browser -> CloudFront -> S3 (React SPA)
                       -> /api/* -> public ALB :80 (CloudFront only) -> Gateway (FastAPI, Fargate)
  Gateway -> Cognito JWKS (sign-in), DynamoDB (chats), Valkey (per-user token buckets)
          -> OpenSearch (chat search; filled from the DynamoDB streams by an indexer Lambda)
          -> internal ALB :8080 -> Inference (llama.cpp llama-server)
               inference_compute=cpu (default): Fargate, 4 vCPU
               inference_compute=gpu: ECS on EC2 GPU instances (g4dn.xlarge, NVIDIA T4)
  See docs/DESIGN.md.

The model file (GGUF) lives in an S3 bucket that is NOT managed by this stack,
so it survives cdk destroy and you do not re-upload ~1.3 GB every session.
An init container (ModelFetcher) copies the model from S3 into a task-local
volume before llama-server starts.

Every value marked SPEC: is a design decision. Override any of them at deploy
time without editing this file, for example:
  cdk deploy -c inference_slots=1 -c alb_idle_timeout_s=15
  cdk deploy -c inference_compute=gpu -c gpu_instance_type=g4dn.xlarge
"""
import hashlib
import os

from aws_cdk import (
    CfnOutput,
    Duration,
    RemovalPolicy,
    Stack,
    aws_autoscaling as autoscaling,
    aws_cloudwatch as cw,
    aws_cloudwatch_actions as cw_actions,
    aws_ec2 as ec2,
    aws_ecr_assets as ecr_assets,
    aws_ecs as ecs,
    aws_elasticloadbalancingv2 as elbv2,
    aws_iam as iam,
    aws_logs as logs,
    aws_s3 as s3,
    aws_sns as sns,
    aws_sns_subscriptions as subs,
)
from constructs import Construct

from auth import Auth
from chat_store import ChatStore
from frontend import ORIGIN_VERIFY_HEADER, Frontend
from rate_limit_store import RateLimitStore
from search_store import SearchStore

# Explicit mapping: CDK construct name -> services/ directory.
# Do not derive directory names with string manipulation (see Week 4 notes).
SERVICE_DIRS = {
    "Gateway": "gateway",
    "Inference": "inference",
    "ModelFetcher": "model_fetcher",
}
SERVICES_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "services")

METRIC_NAMESPACE = "INFO7375/LLM"

# SPEC defaults. Each one can be overridden with -c name=value.
DEFAULTS = {
    # Inference tier sizing
    "inference_cpu": "4096",          # SPEC: Fargate vCPU units (4096 = 4 vCPU)
    "inference_memory": "8192",       # SPEC: MiB. Model + KV cache must fit.
    "inference_count": "1",           # SPEC: number of inference tasks
    "inference_slots": "4",           # SPEC: llama-server --parallel (decode slots)
    "inference_ctx": "8192",          # SPEC: total --ctx-size, SPLIT across slots
    "inference_threads": "4",         # SPEC: --threads, usually = vCPU count
    # GPU inference (inference_compute=gpu). Everything else in the stack stays the same.
    "inference_compute": "cpu",       # SPEC: cpu = Fargate | gpu = ECS on EC2 GPU instances
    "gpu_instance_type": "g4dn.xlarge",  # SPEC: 1 NVIDIA T4 (16 GB), 4 vCPU, 16 GiB RAM
    "gpu_layers": "99",               # SPEC: llama-server --n-gpu-layers (99 = every layer)
    "gpu_memory_mib": "12288",        # SPEC: container memory reservation on the instance
    "gpu_root_volume_gb": "60",       # SPEC: instance disk (CUDA image + model + logs)
    "gpu_health_grace_s": "480",      # SPEC: CUDA image pull + model copy take longer
    # Gateway tier sizing and behavior
    "gateway_cpu": "512",             # SPEC
    "gateway_memory": "1024",         # SPEC
    "gateway_count": "1",             # SPEC
    "inference_read_timeout_s": "60", # SPEC: max silence between upstream chunks
    "safety_mode": "input_output",    # SPEC: off | input | output | input_output (output = streaming leak guard)
    "enable_thinking": "false",       # SPEC: Qwen3.5 thinking mode (Break bonus)
    # Network / lifecycle
    "alb_idle_timeout_s": "60",       # SPEC: applies to BOTH ALBs
    "health_grace_s": "240",          # SPEC: seconds before ECS trusts health checks
    # Chat app (docs/DESIGN.md)
    "user_bucket_tokens": "1200",     # per-user token bucket capacity (small, for the demo)
    "user_refill_per_min": "200",     # per-user refill, tokens per minute
    "max_output_tokens": "512",       # SPEC: server-side cap on max_tokens
    "history_msg_tokens": "100",      # each past message is sent back as its first N tokens
    "loadtest_route": "off",          # SPEC: on = /v1/chat open for load tests (user_id from body)
    "expose_debug": "false",          # SPEC: /debug/* on the public path
    "cache_name": "llm-ratelimit",    # ElastiCache Serverless cache name
    "search_instance_type": "t3.small.search",  # SPEC: OpenSearch data node (1 node)
    "search_volume_gb": "10",         # SPEC: gp3 volume per node
    # Alerts (SNS email). The address gets a confirmation email after the first deploy.
    "alert_email": "abhinav.lakkimsetty@freshworks.com",
    "queue_alarm_threshold": "100",   # alarm when llama-server has more than N requests queued
    # CloudFront origin-facing managed prefix list. This id is for us-east-1; look up another
    # region's with: aws ec2 describe-managed-prefix-lists --filters
    #   Name=prefix-list-name,Values=com.amazonaws.global.cloudfront.origin-facing
    "cloudfront_prefix_list_id": "pl-3b927c52",
    "public_alb_access": "open",      # open = ALB reachable from the internet too (load tests);
                                      # cloudfront = only CloudFront (prefix list + secret header)
}


class LlmServingStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        def ctx(name: str) -> str:
            value = self.node.try_get_context(name)
            return str(value) if value is not None else DEFAULTS[name]

        def ctx_int(name: str) -> int:
            return int(ctx(name))

        model_bucket_name = self.node.try_get_context("model_bucket")
        model_key = self.node.try_get_context("model_key")
        if not model_bucket_name or model_bucket_name.startswith("REPLACE"):
            raise ValueError(
                "Set model_bucket in cdk.json or pass -c model_bucket=NAME. "
                "See RUNBOOK.md step 2."
            )

        # ------------------------------------------------------------------
        # Network
        # ------------------------------------------------------------------
        vpc = ec2.Vpc(self, "Vpc", max_azs=2, nat_gateways=1)
        # Free gateway endpoint: DynamoDB traffic from the gateway skips the NAT gateway.
        vpc.add_gateway_endpoint("DynamoDbEndpoint", service=ec2.GatewayVpcEndpointAwsService.DYNAMODB)
        cluster = ecs.Cluster(self, "Cluster", vpc=vpc, container_insights=True)

        x86 = ecs.RuntimePlatform(
            cpu_architecture=ecs.CpuArchitecture.X86_64,
            operating_system_family=ecs.OperatingSystemFamily.LINUX,
        )

        def image_for(service: str, dockerfile: str = "Dockerfile") -> ecs.ContainerImage:
            return ecs.ContainerImage.from_asset(
                os.path.join(SERVICES_ROOT, SERVICE_DIRS[service]),
                file=dockerfile,
                platform=ecr_assets.Platform.LINUX_AMD64,
            )

        def log_group(name: str) -> logs.LogGroup:
            return logs.LogGroup(
                self,
                name + "Logs",
                retention=logs.RetentionDays.ONE_WEEK,
                removal_policy=RemovalPolicy.DESTROY,
            )

        idle_timeout = Duration.seconds(ctx_int("alb_idle_timeout_s"))

        # ------------------------------------------------------------------
        # Inference tier: ModelFetcher (init) + llama-server
        # ------------------------------------------------------------------
        model_bucket = s3.Bucket.from_bucket_name(self, "ModelBucket", model_bucket_name)

        compute = ctx("inference_compute").lower()
        if compute not in ("cpu", "gpu"):
            raise ValueError("inference_compute must be cpu or gpu, not {!r}".format(compute))
        use_gpu = compute == "gpu"

        if use_gpu:
            # ECS on EC2: the task gets a whole GPU, which Fargate cannot offer. awsvpc keeps
            # the task's own ENI and security group, so the ALB targets it by IP as on Fargate.
            inf_task = ecs.Ec2TaskDefinition(
                self, "InferenceGpuTask", network_mode=ecs.NetworkMode.AWS_VPC
            )
        else:
            inf_task = ecs.FargateTaskDefinition(
                self,
                "InferenceTask",
                cpu=ctx_int("inference_cpu"),
                memory_limit_mib=ctx_int("inference_memory"),
                runtime_platform=x86,
            )
        # Task-local scratch volume (Fargate ephemeral storage, 20 GiB default; on EC2 a
        # Docker volume on the instance's disk).
        inf_task.add_volume(name="models")
        model_bucket.grant_read(inf_task.task_role)

        inf_logs = log_group("Inference")

        fetcher = inf_task.add_container(
            "ModelFetcher",
            image=image_for("ModelFetcher"),
            essential=False,
            # EC2 task definitions need memory set on every container.
            memory_reservation_mib=512 if use_gpu else None,
            environment={
                "MODEL_BUCKET": model_bucket_name,
                "MODEL_KEY": model_key,
                "MODEL_PATH": "/models/model.gguf",
            },
            logging=ecs.LogDrivers.aws_logs(stream_prefix="fetcher", log_group=inf_logs),
        )
        fetcher.add_mount_points(
            ecs.MountPoint(container_path="/models", source_volume="models", read_only=False)
        )

        server_env = {
            "MODEL_PATH": "/models/model.gguf",
            "LLAMA_PARALLEL": ctx("inference_slots"),
            "LLAMA_CTX": ctx("inference_ctx"),
            "LLAMA_THREADS": ctx("inference_threads"),
            "LLAMA_PORT": "8080",
        }
        if use_gpu:
            server_env["LLAMA_GPU_LAYERS"] = ctx("gpu_layers")
            # Kernels compiled from PTX on first use are cached on the instance, so a task
            # restarted there skips the compile (see services/inference/entrypoint.sh).
            server_env["CUDA_CACHE_PATH"] = "/cuda-cache"
            server_env["CUDA_CACHE_MAXSIZE"] = str(1024 * 1024 * 1024)
            inf_task.add_volume(name="cuda-cache", host=ecs.Host(source_path="/var/cache/llama-cuda"))
        server = inf_task.add_container(
            "Inference",
            image=image_for("Inference", "Dockerfile.cuda" if use_gpu else "Dockerfile"),
            essential=True,
            gpu_count=1 if use_gpu else None,
            memory_reservation_mib=ctx_int("gpu_memory_mib") if use_gpu else None,
            environment=server_env,
            port_mappings=[ecs.PortMapping(container_port=8080)],
            logging=ecs.LogDrivers.aws_logs(stream_prefix="inference", log_group=inf_logs),
        )
        server.add_mount_points(
            ecs.MountPoint(container_path="/models", source_volume="models", read_only=True)
        )
        if use_gpu:
            server.add_mount_points(
                ecs.MountPoint(container_path="/cuda-cache", source_volume="cuda-cache", read_only=False)
            )
        server.add_container_dependencies(
            ecs.ContainerDependency(
                container=fetcher,
                condition=ecs.ContainerDependencyCondition.SUCCESS,
            )
        )

        inf_sg = ec2.SecurityGroup(
            self, "InferenceSg", vpc=vpc, description="Inference tasks", allow_all_outbound=True
        )
        if use_gpu:
            count = ctx_int("inference_count")
            # GPU instances in the private subnets, from the ECS-optimized GPU AMI (Amazon
            # Linux 2023 with the NVIDIA driver and container toolkit). One task per instance.
            gpu_role = iam.Role(
                self,
                "InferenceGpuInstanceRole",
                assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
                managed_policies=[
                    # Session Manager access to the instance, for nvidia-smi when debugging.
                    iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSSMManagedInstanceCore"),
                ],
            )
            gpu_instance_sg = ec2.SecurityGroup(
                self,
                "InferenceGpuInstanceSg",
                vpc=vpc,
                description="GPU inference instances (tasks use InferenceSg)",
                allow_all_outbound=True,
            )
            # A launch template, not a launch configuration: AWS no longer lets new accounts
            # create launch configurations.
            gpu_template = ec2.LaunchTemplate(
                self,
                "InferenceGpuLaunchTemplate",
                instance_type=ec2.InstanceType(ctx("gpu_instance_type")),
                machine_image=ecs.EcsOptimizedImage.amazon_linux2023(ecs.AmiHardwareType.GPU),
                role=gpu_role,
                security_group=gpu_instance_sg,
                user_data=ec2.UserData.for_linux(),  # the capacity provider adds the ECS join
                require_imdsv2=True,
                block_devices=[
                    ec2.BlockDevice(
                        device_name="/dev/xvda",
                        volume=ec2.BlockDeviceVolume.ebs(
                            ctx_int("gpu_root_volume_gb"),
                            volume_type=ec2.EbsDeviceVolumeType.GP3,
                            encrypted=True,
                        ),
                    )
                ],
            )
            gpu_asg = autoscaling.AutoScalingGroup(
                self,
                "InferenceGpuAsg",
                vpc=vpc,
                vpc_subnets=ec2.SubnetSelection(subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS),
                launch_template=gpu_template,
                min_capacity=count,
                # One spare so a deployment can start the new task before stopping the old.
                max_capacity=count + 1,
            )
            gpu_capacity = ecs.AsgCapacityProvider(
                self,
                "InferenceGpuCapacity",
                auto_scaling_group=gpu_asg,
                enable_managed_scaling=True,
                enable_managed_termination_protection=False,
                target_capacity_percent=100,
            )
            cluster.add_asg_capacity_provider(gpu_capacity)
            inf_service = ecs.Ec2Service(
                self,
                "InferenceGpuService",
                cluster=cluster,
                task_definition=inf_task,
                desired_count=count,
                security_groups=[inf_sg],
                capacity_provider_strategies=[
                    ecs.CapacityProviderStrategy(
                        capacity_provider=gpu_capacity.capacity_provider_name, weight=1
                    )
                ],
                enable_execute_command=True,
                health_check_grace_period=Duration.seconds(ctx_int("gpu_health_grace_s")),
                min_healthy_percent=100,
                max_healthy_percent=200,
                circuit_breaker=ecs.DeploymentCircuitBreaker(rollback=True),
            )
        else:
            inf_service = ecs.FargateService(
                self,
                "InferenceService",
                cluster=cluster,
                task_definition=inf_task,
                desired_count=ctx_int("inference_count"),
                security_groups=[inf_sg],
                enable_execute_command=True,
                health_check_grace_period=Duration.seconds(ctx_int("health_grace_s")),
            )

        internal_alb = elbv2.ApplicationLoadBalancer(
            self,
            "InternalAlb",
            vpc=vpc,
            internet_facing=False,
            idle_timeout=idle_timeout,
        )
        inf_listener = internal_alb.add_listener(
            "InferenceListener",
            port=8080,
            protocol=elbv2.ApplicationProtocol.HTTP,  # explicit: non-standard port
            open=False,
        )
        inf_listener.add_targets(
            "InferenceTargets",
            port=8080,
            protocol=elbv2.ApplicationProtocol.HTTP,
            targets=[
                inf_service.load_balancer_target(
                    container_name="Inference", container_port=8080
                )
            ],
            health_check=elbv2.HealthCheck(
                path="/health",  # llama-server returns 503 while the model loads
                interval=Duration.seconds(15),
                timeout=Duration.seconds(5),
                healthy_threshold_count=2,
                unhealthy_threshold_count=3,
            ),
            deregistration_delay=Duration.seconds(30),
        )

        # ------------------------------------------------------------------
        # Gateway tier
        # ------------------------------------------------------------------
        gw_task = ecs.FargateTaskDefinition(
            self,
            "GatewayTask",
            cpu=ctx_int("gateway_cpu"),
            memory_limit_mib=ctx_int("gateway_memory"),
            runtime_platform=x86,
        )
        gw_container = gw_task.add_container(
            "Gateway",
            image=image_for("Gateway"),
            essential=True,
            environment={
                "INFERENCE_URL": "http://{}:8080".format(internal_alb.load_balancer_dns_name),
                "INFERENCE_READ_TIMEOUT_S": ctx("inference_read_timeout_s"),
                "SAFETY_MODE": ctx("safety_mode"),
                "ENABLE_THINKING": ctx("enable_thinking"),
                "METRIC_NAMESPACE": METRIC_NAMESPACE,
                "EXPOSE_DEBUG": ctx("expose_debug"),
                "REGION": self.region,
                # Prompt trimming uses one slot's context, so it cannot drift from llama-server.
                "SLOT_CTX": str(ctx_int("inference_ctx") // ctx_int("inference_slots")),
                "MAX_OUTPUT_TOKENS": ctx("max_output_tokens"),
                "HISTORY_MSG_TOKENS": ctx("history_msg_tokens"),
                "USER_BUCKET_TOKENS": ctx("user_bucket_tokens"),
                "USER_REFILL_PER_MIN": ctx("user_refill_per_min"),
                "LOADTEST_ROUTE": ctx("loadtest_route"),
            },
            port_mappings=[ecs.PortMapping(container_port=8000)],
            logging=ecs.LogDrivers.aws_logs(stream_prefix="gateway", log_group=log_group("Gateway")),
        )
        gw_sg = ec2.SecurityGroup(
            self, "GatewaySg", vpc=vpc, description="Gateway tasks", allow_all_outbound=True
        )
        gw_service = ecs.FargateService(
            self,
            "GatewayService",
            cluster=cluster,
            task_definition=gw_task,
            desired_count=ctx_int("gateway_count"),
            security_groups=[gw_sg],
            enable_execute_command=True,
            health_check_grace_period=Duration.seconds(60),
        )
        internal_alb.connections.allow_from(
            gw_sg, ec2.Port.tcp(8080), "Gateway to internal ALB"
        )

        public_alb = elbv2.ApplicationLoadBalancer(
            self,
            "PublicAlb",
            vpc=vpc,
            internet_facing=True,
            idle_timeout=idle_timeout,
        )
        # CloudFront reaches the public ALB with a shared secret header. With
        # public_alb_access=cloudfront, nothing else can: the security group admits only
        # CloudFront's origin-facing prefix list and requests without the header get 403.
        # With public_alb_access=open, the ALB also takes direct traffic from the internet
        # (load tests, scripts); /api/* still requires a Cognito token.
        alb_open = ctx("public_alb_access") == "open"
        origin_secret = self.node.try_get_context("origin_verify_secret") or hashlib.sha256(
            "{}/{}/{}/origin-verify".format(
                os.environ.get("CDK_DEFAULT_ACCOUNT", ""), self.stack_name, self.node.addr
            ).encode()
        ).hexdigest()
        if alb_open:
            public_alb.connections.allow_from(ec2.Peer.any_ipv4(), ec2.Port.tcp(80), "Internet (direct access)")
        else:
            public_alb.connections.allow_from(
                ec2.Peer.prefix_list(ctx("cloudfront_prefix_list_id")),
                ec2.Port.tcp(80),
                "CloudFront origin-facing only",
            )
        public_listener = public_alb.add_listener(
            "PublicListener",
            port=80,
            protocol=elbv2.ApplicationProtocol.HTTP,
            open=False,
            default_action=elbv2.ListenerAction.fixed_response(
                403, content_type="text/plain", message_body="Forbidden"
            ),
        )
        gateway_targets = public_listener.add_targets(
            "GatewayTargets",
            priority=10,
            conditions=[elbv2.ListenerCondition.http_header(ORIGIN_VERIFY_HEADER, [origin_secret])],
            port=8000,
            protocol=elbv2.ApplicationProtocol.HTTP,
            targets=[gw_service.load_balancer_target(container_name="Gateway", container_port=8000)],
            health_check=elbv2.HealthCheck(path="/api/health", interval=Duration.seconds(15)),
            deregistration_delay=Duration.seconds(30),
        )
        if alb_open:
            # No conditions: this replaces the listener's default 403 with a forward.
            public_listener.add_action("DirectAccess", action=elbv2.ListenerAction.forward([gateway_targets]))

        # ------------------------------------------------------------------
        # Chat app: front end, sign-in, conversation store, rate limiter
        # ------------------------------------------------------------------
        frontend = Frontend(
            self,
            "Frontend",
            api_domain_name=public_alb.load_balancer_dns_name,
            origin_secret=origin_secret,
            origin_timeout_s=ctx_int("alb_idle_timeout_s"),
        )
        domain_prefix = self.node.try_get_context("cognito_domain_prefix") or "capstone-chat-{}".format(
            hashlib.sha256(
                (os.environ.get("CDK_DEFAULT_ACCOUNT", "") + self.node.addr).encode()
            ).hexdigest()[:10]
        )
        auth = Auth(self, "Auth", app_url=frontend.url, domain_prefix=domain_prefix)
        chat_store = ChatStore(self, "ChatStore")
        rate_limits = RateLimitStore(self, "RateLimitStore", vpc=vpc, cache_name=ctx("cache_name"))
        search = SearchStore(
            self,
            "SearchStore",
            vpc=vpc,
            conversations=chat_store.conversations,
            messages=chat_store.messages,
            instance_type=ctx("search_instance_type"),
            volume_gb=ctx_int("search_volume_gb"),
        )

        chat_store.grant_gateway(gw_task.task_role)
        rate_limits.grant_connect(gw_task.task_role)
        rate_limits.allow_from(gw_sg)
        search.grant_search(gw_task.task_role)
        search.allow_from(gw_sg)
        for name, value in {
            **auth.gateway_environment(),
            **chat_store.environment(),
            **rate_limits.environment(),
            **search.environment(),
        }.items():
            gw_container.add_environment(name, value)

        frontend.deploy_site({**auth.frontend_config(), "apiBase": "/api"})

        # ------------------------------------------------------------------
        # Dashboard
        # ------------------------------------------------------------------
        def alb_metric(alb, name, stat, label):
            return cw.Metric(
                namespace="AWS/ApplicationELB",
                metric_name=name,
                dimensions_map={"LoadBalancer": alb.load_balancer_full_name},
                statistic=stat,
                period=Duration.minutes(1),
                label=label,
            )

        def llm_metric(name, stat, label):
            return cw.Metric(
                namespace=METRIC_NAMESPACE,
                metric_name=name,
                dimensions_map={"Service": "gateway"},
                statistic=stat,
                period=Duration.minutes(1),
                label=label,
            )

        dashboard = cw.Dashboard(self, "Dashboard", dashboard_name="info7375-llm-serving")
        dashboard.add_widgets(
            cw.GraphWidget(
                title="Slots: busy vs queued (primary instrument)",
                left=[
                    llm_metric("SlotsBusy", "Maximum", "slots busy"),
                    llm_metric("RequestsQueued", "Maximum", "requests queued in llama-server"),
                ],
                width=12,
            ),
            cw.GraphWidget(
                title="Time to first token (ms)",
                left=[
                    llm_metric("TTFTms", "p50", "TTFT p50"),
                    llm_metric("TTFTms", "p99", "TTFT p99"),
                ],
                width=12,
            ),
        )
        dashboard.add_widgets(
            cw.GraphWidget(
                title="Output tokens/s per request (avg) and inference CPU",
                left=[llm_metric("OutputTokensPerSecond", "Average", "tok/s per request")],
                right=[inf_service.metric_cpu_utilization(period=Duration.minutes(1))],
                width=12,
            ),
            cw.GraphWidget(
                title="Rejections and errors",
                left=[
                    llm_metric("SafetyBlocks", "Sum", "safety blocks"),
                    llm_metric("UpstreamErrors", "Sum", "upstream errors"),
                    alb_metric(public_alb, "HTTPCode_ELB_504_Count", "Sum", "public ALB 504"),
                    alb_metric(public_alb, "HTTPCode_ELB_502_Count", "Sum", "public ALB 502"),
                ],
                width=12,
            ),
        )
        dashboard.add_widgets(
            cw.GraphWidget(
                title="ALB target response time p99 (s)",
                left=[
                    alb_metric(public_alb, "TargetResponseTime", "p99", "public ALB (gateway)"),
                    alb_metric(internal_alb, "TargetResponseTime", "p99", "internal ALB (inference)"),
                ],
                width=24,
            ),
        )
        dashboard.add_widgets(
            cw.GraphWidget(
                title="Rate limiter: rejections",
                left=[
                    llm_metric("RateLimited", "Sum", "429 token bucket"),
                    llm_metric("ConcurrentRejected", "Sum", "409 one stream per user"),
                ],
                width=8,
            ),
            cw.GraphWidget(
                title="Tokens charged and refunded per minute",
                left=[
                    llm_metric("TokensCharged", "Sum", "charged (estimate)"),
                    llm_metric("TokensRefunded", "Sum", "refunded"),
                ],
                width=8,
            ),
            cw.GraphWidget(
                title="Actual / estimated tokens",
                left=[
                    llm_metric("TokenEstimateRatio", "p50", "p50"),
                    llm_metric("TokenEstimateRatio", "p90", "p90"),
                ],
                width=8,
            ),
        )

        dashboard.add_widgets(
            cw.GraphWidget(
                title="Search: requests and errors per minute",
                left=[
                    llm_metric("SearchRequests", "Sum", "searches"),
                    llm_metric("SearchErrors", "Sum", "503 search unavailable"),
                    llm_metric("SearchRateLimited", "Sum", "429 search cap"),
                ],
                width=8,
            ),
            cw.GraphWidget(
                title="Search latency (ms, gateway)",
                left=[
                    llm_metric("SearchLatencyMs", "p50", "p50"),
                    llm_metric("SearchLatencyMs", "p95", "p95"),
                ],
                width=8,
            ),
            cw.GraphWidget(
                title="Indexer: stream lag (ms) and dead letters",
                left=[search.indexer.metric("IteratorAge", statistic="Maximum", period=Duration.minutes(1),
                                            label="iterator age max")],
                right=[search.dlq.metric_approximate_number_of_messages_visible(period=Duration.minutes(1),
                                                                             label="DLQ messages")],
                width=8,
            ),
        )

        # ------------------------------------------------------------------
        # Alerts
        # ------------------------------------------------------------------
        # RequestsQueued is llama-server's llamacpp:requests_deferred: requests waiting because
        # every slot is busy. The gateway polls it every few seconds and writes it as a metric.
        alerts_topic = sns.Topic(self, "AlertsTopic", display_name="INFO7375 LLM serving alerts")
        alert_email = ctx("alert_email")
        if alert_email:
            alerts_topic.add_subscription(subs.EmailSubscription(alert_email))
        queue_threshold = ctx_int("queue_alarm_threshold")
        queue_alarm = cw.Alarm(
            self,
            "RequestsQueuedAlarm",
            alarm_name="info7375-llm-requests-queued",
            alarm_description=(
                "More than {} requests are queued in llama-server (every slot busy). "
                "Add slots or inference tasks, or check for a load test.".format(queue_threshold)
            ),
            metric=llm_metric("RequestsQueued", "Maximum", "requests queued in llama-server"),
            threshold=queue_threshold,
            comparison_operator=cw.ComparisonOperator.GREATER_THAN_THRESHOLD,
            evaluation_periods=1,
            datapoints_to_alarm=1,
            treat_missing_data=cw.TreatMissingData.NOT_BREACHING,
        )
        queue_alarm.add_alarm_action(cw_actions.SnsAction(alerts_topic))
        queue_alarm.add_ok_action(cw_actions.SnsAction(alerts_topic))
        dashboard.add_widgets(
            cw.AlarmWidget(title="Alarm: requests queued in llama-server", alarm=queue_alarm, width=24),
        )

        # ------------------------------------------------------------------
        # Outputs
        # ------------------------------------------------------------------
        CfnOutput(self, "AppUrl", value=frontend.url)
        CfnOutput(self, "UserPoolId", value=auth.user_pool.user_pool_id)
        CfnOutput(self, "UserPoolClientId", value=auth.client.user_pool_client_id)
        CfnOutput(self, "CognitoDomain", value=auth.domain_url)
        CfnOutput(self, "PublicAlbDns", value=public_alb.load_balancer_dns_name)
        CfnOutput(self, "ClusterName", value=cluster.cluster_name)
        CfnOutput(self, "GatewayServiceName", value=gw_service.service_name)
        CfnOutput(self, "InferenceServiceName", value=inf_service.service_name)
        CfnOutput(self, "SearchDomainEndpoint", value=search.endpoint)
        CfnOutput(self, "AlertsTopicArn", value=alerts_topic.topic_arn)
        CfnOutput(self, "SearchIndexerName", value=search.indexer.function_name)
        CfnOutput(
            self,
            "DashboardUrl",
            value="https://{}.console.aws.amazon.com/cloudwatch/home?region={}#dashboards:name=info7375-llm-serving".format(
                self.region, self.region
            ),
        )
