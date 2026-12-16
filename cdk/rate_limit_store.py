"""RateLimitStore: ElastiCache Serverless for Valkey, holding the per-user token buckets.

See docs/DESIGN.md, "Rate limiter". Carried over from mid-term 2 Option C, with one
difference: this cache sits in the stack's private subnets (the gateway is already in the
VPC), so it needs no public endpoint. Access is the gateway's security group only, plus IAM
auth (`elasticache:Connect`) with the same SigV4 credential provider the mid-term used.

Engine choice is load-bearing, as in the mid-term: `valkey` has a 100 MB minimum, `redis`
a 1 GB one.
"""

from aws_cdk import ArnFormat, RemovalPolicy, Stack
from aws_cdk import aws_ec2 as ec2
from aws_cdk import aws_elasticache as elasticache
from aws_cdk import aws_iam as iam
from constructs import Construct

CACHE_USER = "default.iam-user"  # system-managed, exists in every region
CACHE_USER_GROUP = "default.iam-user-group"  # all-IAM user group
_COLON = ArnFormat.COLON_RESOURCE_NAME


class RateLimitStore(Construct):
    def __init__(
        self, scope: Construct, construct_id: str, *, vpc: ec2.IVpc, cache_name: str
    ) -> None:
        super().__init__(scope, construct_id)
        self.cache_name = cache_name

        self.security_group = ec2.SecurityGroup(
            self,
            "CacheSg",
            vpc=vpc,
            description="Valkey rate-limit cache",
            allow_all_outbound=False,
        )

        self.cache = elasticache.CfnServerlessCache(
            self,
            "Cache",
            serverless_cache_name=cache_name,
            engine="valkey",  # NOT "redis": 1 GB minimum storage
            major_engine_version="9",
            description="Per-user token buckets for the LLM gateway",
            user_group_id=CACHE_USER_GROUP,
            subnet_ids=vpc.select_subnets(
                subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS
            ).subnet_ids[:3],
            security_group_ids=[self.security_group.security_group_id],
            cache_usage_limits=elasticache.CfnServerlessCache.CacheUsageLimitsProperty(
                data_storage=elasticache.CfnServerlessCache.DataStorageProperty(
                    maximum=1, unit="GB"
                ),
                ecpu_per_second=elasticache.CfnServerlessCache.ECPUPerSecondProperty(
                    maximum=5000
                ),
            ),
        )
        self.cache.apply_removal_policy(RemovalPolicy.DESTROY)

    def allow_from(self, peer: ec2.ISecurityGroup) -> None:
        self.security_group.add_ingress_rule(
            peer, ec2.Port.tcp(6379), "Gateway to Valkey"
        )

    def grant_connect(self, role: iam.IGrantable) -> None:
        """elasticache:Connect on BOTH the cache and the user: the IAM token is signed against
        the user and authorized against the cache."""
        stack = Stack.of(self)
        role.grant_principal.add_to_principal_policy(
            iam.PolicyStatement(
                actions=["elasticache:Connect"],
                resources=[
                    stack.format_arn(
                        service="elasticache",
                        resource="serverlesscache",
                        resource_name=self.cache_name,
                        arn_format=_COLON,
                    ),
                    stack.format_arn(
                        service="elasticache",
                        resource="user",
                        resource_name=CACHE_USER,
                        arn_format=_COLON,
                    ),
                ],
            )
        )

    def environment(self) -> dict:
        return {
            # attr_endpoint_address, not attr_endpoint (aws-cdk#28246)
            "CACHE_ENDPOINT": self.cache.attr_endpoint_address,
            "CACHE_PORT": "6379",
            "CACHE_NAME": self.cache_name,
            "CACHE_USER_ID": CACHE_USER,
        }
