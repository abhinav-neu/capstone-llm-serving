"""SearchStore: chat search on Amazon OpenSearch Service. docs/DESIGN.md, "Search".

  DynamoDB streams (Conversations, Messages) -> indexer Lambda -> OpenSearch domain
  Gateway GET /api/search -> OpenSearch (read) + DynamoDB ownership check

One t3.small.search node in one private subnet: about $27.50 a month, no failover. The domain
has no public endpoint; only the gateway and the indexer security groups reach port 443, and
both sign requests with SigV4 as their IAM roles (no fine-grained access control).
Everything is DESTROY, so `cdk destroy` leaves nothing behind.
"""
import os

from aws_cdk import Duration, RemovalPolicy, Stack
from aws_cdk import aws_dynamodb as dynamodb
from aws_cdk import aws_ec2 as ec2
from aws_cdk import aws_iam as iam
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_lambda_event_sources as sources
from aws_cdk import aws_logs as logs
from aws_cdk import aws_opensearchservice as opensearch
from aws_cdk import aws_sqs as sqs
from constructs import Construct

INDEXER_DIR = os.path.join(os.path.dirname(__file__), "..", "services", "search_indexer")
INDEX_ALIAS = "chats"


class SearchStore(Construct):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        vpc: ec2.IVpc,
        conversations: dynamodb.ITable,
        messages: dynamodb.ITable,
        instance_type: str = "t3.small.search",
        volume_gb: int = 10,
    ) -> None:
        super().__init__(scope, construct_id)

        self.security_group = ec2.SecurityGroup(
            self, "SearchSg", vpc=vpc, description="OpenSearch chat search domain", allow_all_outbound=False
        )
        # One node, so one subnet (zone awareness off).
        subnet = vpc.select_subnets(subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS).subnets[0]
        self.domain = opensearch.Domain(
            self,
            "Domain",
            version=opensearch.EngineVersion.OPENSEARCH_2_19,
            capacity=opensearch.CapacityConfig(
                data_nodes=1,
                data_node_instance_type=instance_type,
                multi_az_with_standby_enabled=False,
            ),
            ebs=opensearch.EbsOptions(volume_size=volume_gb, volume_type=ec2.EbsDeviceVolumeType.GP3),
            zone_awareness=opensearch.ZoneAwarenessConfig(enabled=False),
            vpc=vpc,
            vpc_subnets=[ec2.SubnetSelection(subnets=[subnet])],
            security_groups=[self.security_group],
            enforce_https=True,
            node_to_node_encryption=True,
            encryption_at_rest=opensearch.EncryptionAtRestOptions(enabled=True),
            removal_policy=RemovalPolicy.DESTROY,
        )
        self.endpoint = "https://" + self.domain.domain_endpoint

        # ---- Indexer: both streams -> one Lambda -> _bulk ----
        self.indexer_sg = ec2.SecurityGroup(
            self, "IndexerSg", vpc=vpc, description="Search indexer Lambda", allow_all_outbound=True
        )
        self.allow_from(self.indexer_sg)
        self.dlq = sqs.Queue(
            self, "IndexerDlq", retention_period=Duration.days(14), removal_policy=RemovalPolicy.DESTROY
        )
        self.indexer = lambda_.Function(
            self,
            "Indexer",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="handler.handler",
            # Standard library + the runtime's boto3: nothing to bundle.
            code=lambda_.Code.from_asset(INDEXER_DIR, exclude=["tests", "__pycache__", "*.pyc"]),
            memory_size=256,
            timeout=Duration.seconds(120),  # stream batches take ~1 s; a backfill takes longer
            vpc=vpc,
            vpc_subnets=ec2.SubnetSelection(subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS),
            security_groups=[self.indexer_sg],
            environment={
                "SEARCH_ENDPOINT": self.endpoint,
                "SEARCH_INDEX": INDEX_ALIAS,
                "CONVERSATIONS_TABLE": conversations.table_name,
                "MESSAGES_TABLE": messages.table_name,
            },
            log_group=logs.LogGroup(
                self, "IndexerLogs", retention=logs.RetentionDays.ONE_WEEK, removal_policy=RemovalPolicy.DESTROY
            ),
        )
        # The indexer owns the index: create it, write documents, delete chats.
        self.domain.grant_read_write(self.indexer)
        # Backfill scans both tables.
        conversations.grant_read_data(self.indexer)
        messages.grant_read_data(self.indexer)
        for table in (conversations, messages):
            self.indexer.add_event_source(
                sources.DynamoEventSource(
                    table,
                    starting_position=lambda_.StartingPosition.LATEST,
                    batch_size=100,
                    max_batching_window=Duration.seconds(1),
                    bisect_batch_on_error=True,
                    retry_attempts=5,
                    report_batch_item_failures=True,
                    on_failure=sources.SqsDlq(self.dlq),
                )
            )

    def allow_from(self, peer: ec2.ISecurityGroup) -> None:
        self.security_group.add_ingress_rule(peer, ec2.Port.tcp(443), "HTTPS to OpenSearch")

    def grant_search(self, role: iam.IGrantable) -> None:
        """Read-only: POST/GET _search on the chats alias and its versioned indexes."""
        arn = self.domain.domain_arn
        role.grant_principal.add_to_principal_policy(
            iam.PolicyStatement(
                actions=["es:ESHttpGet", "es:ESHttpPost"],
                resources=[
                    "{}/{}/_search".format(arn, INDEX_ALIAS),
                    "{}/{}-*/_search".format(arn, INDEX_ALIAS),
                ],
            )
        )

    def environment(self) -> dict:
        return {"SEARCH_ENDPOINT": self.endpoint, "SEARCH_INDEX": INDEX_ALIAS}
