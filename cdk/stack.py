"""INFO7375 capstone: LLM serving stack ("Design Claude" core).

Architecture:
  Browser -> CloudFront -> S3 (React SPA)
                       -> /api/* -> public ALB :80 (CloudFront only) -> Gateway (FastAPI, Fargate)
  Gateway -> Cognito JWKS (sign-in), DynamoDB (chats), Valkey (per-user token buckets)
          -> internal ALB :8080 -> Inference (llama.cpp llama-server, Fargate CPU or EC2 Spot GPU)
  See docs/DESIGN.md.

The model file (GGUF) lives in an S3 bucket that is NOT managed by this stack,
so it survives cdk destroy and you do not re-upload ~1.3 GB every session.
An init container (ModelFetcher) copies the model from S3 into a task-local
volume before llama-server starts.

Every value marked SPEC: is a design decision. Override any of them at deploy
time without editing this file, for example:
  cdk deploy -c inference_slots=1 -c alb_idle_timeout_s=15
"""

import hashlib
import os

from aws_cdk import (
    CfnOutput,
    Duration,
    RemovalPolicy,
    Stack,
    aws_cloudwatch as cw,
    aws_ec2 as ec2,
    aws_ecr_assets as ecr_assets,
    aws_ecs as ecs,
    aws_elasticloadbalancingv2 as elbv2,
    aws_logs as logs,
    aws_s3 as s3,
    aws_autoscaling as autoscaling,
    aws_iam as iam,
)
from constructs import Construct

from auth import Auth
from chat_store import ChatStore
from frontend import ORIGIN_VERIFY_HEADER, Frontend
from rate_limit_store import RateLimitStore

# Explicit mapping: CDK construct name -> services/ directory.
# Do not derive directory names with string manipulation (see Week 4 notes).
SERVICE_DIRS = {
    "Gateway": "gateway",
    "Inference": "inference",
    "ModelFetcher": "model_fetcher",
}
SERVICES_ROOT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "services"
)

METRIC_NAMESPACE = "INFO7375/LLM"

# SPEC defaults. Each one can be overridden with -c name=value.
DEFAULTS = {
    # Inference tier sizing
    "inference_cpu": "4096",  # SPEC: Fargate vCPU units (4096 = 4 vCPU)
    "inference_memory": "8192",  # SPEC: MiB. Model + KV cache must fit.
    "inference_count": "1",  # SPEC: number of inference tasks
    "inference_slots": "4",  # SPEC: llama-server --parallel (decode slots)
    "inference_ctx": "8192",  # SPEC: total --ctx-size, SPLIT across slots
    "inference_threads": "4",  # SPEC: --threads, usually = vCPU count
    # Gateway tier sizing and behavior
    "gateway_cpu": "512",  # SPEC
    "gateway_memory": "1024",  # SPEC
    "gateway_count": "1",  # SPEC
    "inference_read_timeout_s": "60",  # SPEC: max silence between upstream chunks
    "safety_mode": "off",  # SPEC: off | input | input_output
    "enable_thinking": "false",  # SPEC: Qwen3.5 thinking mode (Break bonus)
    # Network / lifecycle
    "alb_idle_timeout_s": "60",  # SPEC: applies to BOTH ALBs
    "health_grace_s": "240",  # SPEC: seconds before ECS trusts health checks
    # Chat app (docs/DESIGN.md)
    "user_bucket_tokens": "6000",  # SPEC: per-user token bucket capacity
    "user_refill_per_min": "3000",  # SPEC: per-user refill, tokens per minute
    "max_output_tokens": "512",  # SPEC: server-side cap on max_tokens
    "loadtest_route": "off",  # SPEC: on = /v1/chat open for load tests (user_id from body)
    "expose_debug": "false",  # SPEC: /debug/* on the public path
    "cache_name": "llm-ratelimit",  # ElastiCache Serverless cache name
    # CloudFront origin-facing managed prefix list. This id is for us-east-1; look up another
    # region's with: aws ec2 describe-managed-prefix-lists --filters
    #   Name=prefix-list-name,Values=com.amazonaws.global.cloudfront.origin-facing
    "cloudfront_prefix_list_id": "pl-3b927c52",
    "gpu_instance_type": "g6f.large",
    "gpu_layers": "999",
    "gpu_image": "ghcr.io/ggml-org/llama.cpp:server-cuda",
    "cpu_image": "ghcr.io/ggml-org/llama.cpp:server-b12973",
    "gpu_min_capacity": "1",
    "gpu_max_capacity": "1",
    "gpu_desired_capacity": "1",
    "gpu_root_volume_gb": "50",
}
GPU_PROFILES = {
    "g6f.large": {
        "gpu_count": "0.125",
        "container_memory": 4096,
        "threads": 2,
    },
    "g6f.xlarge": {
        "gpu_count": "0.125",
        "container_memory": 8192,
        "threads": 4,
    },
    "g4dn.xlarge": {
        "gpu_count": "1",
        "container_memory": 12288,
        "threads": 4,
    },
    "g5.xlarge": {
        "gpu_count": "1",
        "container_memory": 12288,
        "threads": 4,
    },
}


class LlmServingStack(Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        compute_type: str = "cpu",
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        if compute_type not in ("cpu", "gpu"):
            raise ValueError("compute_type must be cpu or gpu")
        self.compute_type = compute_type
        self.is_gpu = compute_type == "gpu"

        def ctx(name: str) -> str:
            value = self.node.try_get_context(name)
            return str(value) if value is not None else DEFAULTS[name]

        def ctx_int(name: str) -> int:
            return int(ctx(name))

        if ctx_int("inference_slots") < 1 or ctx_int("inference_ctx") < ctx_int(
            "inference_slots"
        ):
            raise ValueError("Invalid inference_slots or inference_ctx")
        environment = (self.node.try_get_context("environment") or "").strip().lower()
        if environment:
            metric_namespace = f"{METRIC_NAMESPACE}/{environment}/{self.compute_type}"

            dashboard_name = f"info7375-llm-serving-{environment}-{self.compute_type}"

            cache_name = f"{ctx('cache_name')}-{environment}-{self.compute_type}"
        else:
            # Preserve existing deployment naming
            metric_namespace = METRIC_NAMESPACE + ("/GPU" if self.is_gpu else "")

            dashboard_name = "info7375-llm-serving" + ("-gpu" if self.is_gpu else "")

            cache_name = ctx("cache_name")

            if self.is_gpu and cache_name == DEFAULTS["cache_name"]:
                cache_name += "-gpu"

        gpu_profile = None

        if self.is_gpu:
            instance_type = ctx("gpu_instance_type")

            if instance_type not in GPU_PROFILES:
                raise ValueError(f"Unsupported GPU instance type: {instance_type}")

            gpu_profile = GPU_PROFILES[instance_type]
            # One task definition must fit every host in the selected Spot pool.
            # Preserve the smaller profile's 4 GiB limit and two threads on either host.
            spot_types = [instance_type]
            if instance_type == "g6f.large":
                spot_types.append("g6f.xlarge")
            for candidate in spot_types:
                host = GPU_PROFILES[candidate]
                if (
                    host["gpu_count"] != gpu_profile["gpu_count"]
                    or host["container_memory"] < gpu_profile["container_memory"]
                    or host["threads"] < gpu_profile["threads"]
                ):
                    raise ValueError(f"Incompatible Spot override: {candidate}")
            if ctx_int("inference_count") > ctx_int("gpu_desired_capacity"):
                raise ValueError("Each GPU inference task needs its own EC2 instance")

        model_bucket_name = self.node.try_get_context("model_bucket")
        model_key = self.node.try_get_context("model_key")
        if not model_key:
            raise ValueError("Pass -c model_key=models/<model>.gguf")
        if not model_bucket_name or model_bucket_name.startswith("REPLACE"):
            raise ValueError(
                "Set model_bucket in cdk.json or pass -c model_bucket=NAME. "
                "See RUNBOOK.md step 2."
            )

        # ------------------------------------------------------------------
        # Network
        # ------------------------------------------------------------------
        # Optional account-specific AZs for a new GPU stack only.
        zone_context = self.node.try_get_context("gpu_azs") if self.is_gpu else None
        if zone_context:
            zones = [az.strip() for az in str(zone_context).split(",")]
            if len(set(zones)) != len(zones) or len(zones) < 2 or not all(zones):
                raise ValueError(
                    "gpu_azs requires at least two distinct availability zones"
                )
            vpc = ec2.Vpc(self, "Vpc", availability_zones=zones, nat_gateways=1)
        else:
            vpc = ec2.Vpc(self, "Vpc", max_azs=2, nat_gateways=1)
        # Free gateway endpoint: DynamoDB traffic from the gateway skips the NAT gateway.
        vpc.add_gateway_endpoint(
            "DynamoDbEndpoint", service=ec2.GatewayVpcEndpointAwsService.DYNAMODB
        )
        cluster = ecs.Cluster(
            self,
            "Cluster",
            vpc=vpc,
            container_insights_v2=ecs.ContainerInsights.ENABLED,
        )
        gpu_capacity_provider = None

        if self.is_gpu:

            gpu_instance_role = iam.Role(
                self,
                "GpuInstanceRole",
                assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
            )

            gpu_instance_role.add_managed_policy(
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "service-role/AmazonEC2ContainerServiceforEC2Role"
                )
            )
            # add_asg_capacity_provider configures ECS_CLUSTER on the host.
            gpu_user_data = ec2.UserData.for_linux()
            gpu_user_data.add_commands(
                "echo ECS_ENABLE_GPU_SUPPORT=true >> /etc/ecs/ecs.config",
                "echo ECS_ENABLE_SPOT_INSTANCE_DRAINING=true >> /etc/ecs/ecs.config",
            )

            gpu_launch_template = ec2.LaunchTemplate(
                self,
                "GpuLaunchTemplate",
                instance_type=ec2.InstanceType(ctx("gpu_instance_type")),
                machine_image=ecs.EcsOptimizedImage.amazon_linux2023(
                    ecs.AmiHardwareType.GPU
                ),
                role=gpu_instance_role,
                user_data=gpu_user_data,
                require_imdsv2=True,
                block_devices=[
                    ec2.BlockDevice(
                        device_name="/dev/xvda",
                        volume=ec2.BlockDeviceVolume.ebs(
                            ctx_int("gpu_root_volume_gb"),
                            encrypted=True,
                            delete_on_termination=True,
                        ),
                    )
                ],
            )
            gpu_asg = autoscaling.AutoScalingGroup(
                self,
                "GpuAutoScalingGroup",
                vpc=vpc,
                vpc_subnets=ec2.SubnetSelection(
                    subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS
                ),
                min_capacity=ctx_int("gpu_min_capacity"),
                max_capacity=ctx_int("gpu_max_capacity"),
                desired_capacity=ctx_int("gpu_desired_capacity"),
                mixed_instances_policy=autoscaling.MixedInstancesPolicy(
                    launch_template=gpu_launch_template,
                    launch_template_overrides=[
                        autoscaling.LaunchTemplateOverrides(
                            instance_type=ec2.InstanceType(candidate)
                        )
                        for candidate in spot_types
                    ],
                    instances_distribution=autoscaling.InstancesDistribution(
                        on_demand_base_capacity=0,
                        on_demand_percentage_above_base_capacity=0,
                        spot_allocation_strategy=(
                            autoscaling.SpotAllocationStrategy.PRICE_CAPACITY_OPTIMIZED
                        ),
                    ),
                ),
            )
            gpu_capacity_provider = ecs.AsgCapacityProvider(
                self,
                "GpuCapacityProvider",
                auto_scaling_group=gpu_asg,
                enable_managed_scaling=False,
                enable_managed_termination_protection=False,
            )

            cluster.add_asg_capacity_provider(gpu_capacity_provider)

        x86 = ecs.RuntimePlatform(
            cpu_architecture=ecs.CpuArchitecture.X86_64,
            operating_system_family=ecs.OperatingSystemFamily.LINUX,
        )

        def image_for(service: str) -> ecs.ContainerImage:

            build_args = {}

            if service == "Inference":
                build_args["LLAMA_IMAGE"] = (
                    ctx("gpu_image") if self.is_gpu else ctx("cpu_image")
                )

            return ecs.ContainerImage.from_asset(
                os.path.join(SERVICES_ROOT, SERVICE_DIRS[service]),
                platform=ecr_assets.Platform.LINUX_AMD64,
                build_args=build_args,
            )

        def log_group(name: str) -> logs.LogGroup:
            return logs.LogGroup(
                self,
                name + "Logs",
                retention=logs.RetentionDays.ONE_WEEK,
                removal_policy=RemovalPolicy.RETAIN,
            )

        idle_timeout = Duration.seconds(ctx_int("alb_idle_timeout_s"))

        # ------------------------------------------------------------------
        # Inference tier: ModelFetcher (init) + llama-server
        # ------------------------------------------------------------------
        model_bucket = s3.Bucket.from_bucket_name(
            self, "ModelBucket", model_bucket_name
        )

        if self.is_gpu:
            inf_task = ecs.Ec2TaskDefinition(
                self, "InferenceTask", network_mode=ecs.NetworkMode.AWS_VPC
            )
        else:
            inf_task = ecs.FargateTaskDefinition(
                self,
                "InferenceTask",
                cpu=ctx_int("inference_cpu"),
                memory_limit_mib=ctx_int("inference_memory"),
                runtime_platform=x86,
            )
        # The init container writes the model. The server mounts it read-only.
        inf_task.add_volume(name="models")
        model_bucket.grant_read(inf_task.task_role)

        inf_logs = log_group("Inference")

        fetcher = inf_task.add_container(
            "ModelFetcher",
            image=image_for("ModelFetcher"),
            essential=False,
            memory_limit_mib=1024 if self.is_gpu else None,
            environment={
                "MODEL_BUCKET": model_bucket_name,
                "MODEL_KEY": model_key,
                "MODEL_PATH": "/models/model.gguf",
            },
            logging=ecs.LogDrivers.aws_logs(
                stream_prefix="fetcher", log_group=inf_logs
            ),
        )
        fetcher.add_mount_points(
            ecs.MountPoint(
                container_path="/models", source_volume="models", read_only=False
            )
        )

        server = inf_task.add_container(
            "Inference",
            image=image_for("Inference"),
            essential=True,
            memory_limit_mib=gpu_profile["container_memory"] if gpu_profile else None,
            environment={
                "MODEL_PATH": "/models/model.gguf",
                "LLAMA_PARALLEL": ctx("inference_slots"),
                "LLAMA_CTX": ctx("inference_ctx"),
                "LLAMA_THREADS": (
                    str(gpu_profile["threads"])
                    if gpu_profile
                    else ctx("inference_threads")
                ),
                "LLAMA_PORT": "8080",
                "LLAMA_EXTRA_ARGS": (
                    f"--n-gpu-layers {ctx('gpu_layers')}"
                    if self.is_gpu
                    else "--n-gpu-layers 0"
                ),
            },
            port_mappings=[ecs.PortMapping(container_port=8080)],
            logging=ecs.LogDrivers.aws_logs(
                stream_prefix="inference", log_group=inf_logs
            ),
        )
        server.add_mount_points(
            ecs.MountPoint(
                container_path="/models", source_volume="models", read_only=True
            )
        )
        server.add_container_dependencies(
            ecs.ContainerDependency(
                container=fetcher,
                condition=ecs.ContainerDependencyCondition.SUCCESS,
            )
        )

        inf_sg = ec2.SecurityGroup(
            self,
            "InferenceSg",
            vpc=vpc,
            description="Inference tasks",
            allow_all_outbound=True,
        )
        service_options = dict(
            cluster=cluster,
            task_definition=inf_task,
            desired_count=ctx_int("inference_count"),
            security_groups=[inf_sg],
            enable_execute_command=True,
            circuit_breaker=ecs.DeploymentCircuitBreaker(rollback=True),
            health_check_grace_period=Duration.seconds(ctx_int("health_grace_s")),
        )
        if self.is_gpu:
            # CloudFormation takes strings for both fractional and full GPUs.
            # ModelFetcher is container 0. Only Inference (container 1) uses CUDA.
            cfn_task = inf_task.node.default_child
            cfn_task.add_property_override(
                "ContainerDefinitions.1.ResourceRequirements",
                [{"Type": "GPU", "Value": gpu_profile["gpu_count"]}],
            )
            inf_service = ecs.Ec2Service(
                self,
                "InferenceService",
                capacity_provider_strategies=[
                    ecs.CapacityProviderStrategy(
                        capacity_provider=gpu_capacity_provider.capacity_provider_name,
                        weight=1,
                    )
                ],
                # Each task occupies the entire GPU slice. Release it before updating.
                min_healthy_percent=0,
                max_healthy_percent=100,
                **service_options,
            )
            for resource in cluster.node.find_all():
                if (
                    getattr(resource, "cfn_resource_type", "")
                    == "AWS::ECS::ClusterCapacityProviderAssociations"
                ):
                    inf_service.node.add_dependency(resource)
        else:
            inf_service = ecs.FargateService(
                self, "InferenceService", min_healthy_percent=100, **service_options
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
                "INFERENCE_URL": "http://{}:8080".format(
                    internal_alb.load_balancer_dns_name
                ),
                "INFERENCE_READ_TIMEOUT_S": ctx("inference_read_timeout_s"),
                "SAFETY_MODE": ctx("safety_mode"),
                "ENABLE_THINKING": ctx("enable_thinking"),
                "METRIC_NAMESPACE": metric_namespace,
                "EXPOSE_DEBUG": ctx("expose_debug"),
                "REGION": self.region,
                # Prompt trimming uses one slot's context, so it cannot drift from llama-server.
                "SLOT_CTX": str(ctx_int("inference_ctx") // ctx_int("inference_slots")),
                "MAX_OUTPUT_TOKENS": ctx("max_output_tokens"),
                "USER_BUCKET_TOKENS": ctx("user_bucket_tokens"),
                "USER_REFILL_PER_MIN": ctx("user_refill_per_min"),
                "LOADTEST_ROUTE": ctx("loadtest_route"),
            },
            port_mappings=[ecs.PortMapping(container_port=8000)],
            logging=ecs.LogDrivers.aws_logs(
                stream_prefix="gateway", log_group=log_group("Gateway")
            ),
        )
        gw_sg = ec2.SecurityGroup(
            self,
            "GatewaySg",
            vpc=vpc,
            description="Gateway tasks",
            allow_all_outbound=True,
        )
        gw_service = ecs.FargateService(
            self,
            "GatewayService",
            cluster=cluster,
            task_definition=gw_task,
            circuit_breaker=ecs.DeploymentCircuitBreaker(rollback=True),
            min_healthy_percent=100,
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
        # Only CloudFront may reach the public ALB: its origin-facing prefix list at the
        # security group, and a shared secret header at the listener. Anything else gets 403.
        origin_secret = (
            self.node.try_get_context("origin_verify_secret")
            or hashlib.sha256(
                "{}/{}/{}/origin-verify".format(
                    os.environ.get("CDK_DEFAULT_ACCOUNT", ""),
                    self.stack_name,
                    self.node.addr,
                ).encode()
            ).hexdigest()
        )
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
        public_listener.add_targets(
            "GatewayTargets",
            priority=10,
            conditions=[
                elbv2.ListenerCondition.http_header(
                    ORIGIN_VERIFY_HEADER, [origin_secret]
                )
            ],
            port=8000,
            protocol=elbv2.ApplicationProtocol.HTTP,
            targets=[
                gw_service.load_balancer_target(
                    container_name="Gateway", container_port=8000
                )
            ],
            health_check=elbv2.HealthCheck(
                path="/api/health", interval=Duration.seconds(15)
            ),
            deregistration_delay=Duration.seconds(30),
        )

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
        domain_prefix = self.node.try_get_context(
            "cognito_domain_prefix"
        ) or "capstone-chat-{}".format(
            hashlib.sha256(
                (os.environ.get("CDK_DEFAULT_ACCOUNT", "") + self.node.addr).encode()
            ).hexdigest()[:10]
        )
        auth = Auth(self, "Auth", app_url=frontend.url, domain_prefix=domain_prefix)
        chat_store = ChatStore(self, "ChatStore")
        rate_limits = RateLimitStore(
            self, "RateLimitStore", vpc=vpc, cache_name=cache_name
        )

        chat_store.grant_gateway(gw_task.task_role)
        rate_limits.grant_connect(gw_task.task_role)
        rate_limits.allow_from(gw_sg)
        for name, value in {
            **auth.gateway_environment(),
            **chat_store.environment(),
            **rate_limits.environment(),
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
                namespace=metric_namespace,
                metric_name=name,
                dimensions_map={"Service": "gateway"},
                statistic=stat,
                period=Duration.minutes(1),
                label=label,
            )

        dashboard = cw.Dashboard(self, "Dashboard", dashboard_name=dashboard_name)
        dashboard.add_widgets(
            cw.GraphWidget(
                title="Slots: busy vs queued (primary instrument)",
                left=[
                    llm_metric("SlotsBusy", "Maximum", "slots busy"),
                    llm_metric(
                        "RequestsQueued", "Maximum", "requests queued in llama-server"
                    ),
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
                left=[
                    llm_metric("OutputTokensPerSecond", "Average", "tok/s per request")
                ],
                right=[inf_service.metric_cpu_utilization(period=Duration.minutes(1))],
                width=12,
            ),
            cw.GraphWidget(
                title="Rejections and errors",
                left=[
                    llm_metric("SafetyBlocks", "Sum", "safety blocks"),
                    llm_metric("UpstreamErrors", "Sum", "upstream errors"),
                    alb_metric(
                        public_alb, "HTTPCode_ELB_504_Count", "Sum", "public ALB 504"
                    ),
                    alb_metric(
                        public_alb, "HTTPCode_ELB_502_Count", "Sum", "public ALB 502"
                    ),
                ],
                width=12,
            ),
        )
        dashboard.add_widgets(
            cw.GraphWidget(
                title="ALB target response time p99 (s)",
                left=[
                    alb_metric(
                        public_alb, "TargetResponseTime", "p99", "public ALB (gateway)"
                    ),
                    alb_metric(
                        internal_alb,
                        "TargetResponseTime",
                        "p99",
                        "internal ALB (inference)",
                    ),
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
        CfnOutput(
            self,
            "DashboardUrl",
            value="https://{}.console.aws.amazon.com/cloudwatch/home?region={}#dashboards:name={}".format(
                self.region, self.region, dashboard_name
            ),
        )
