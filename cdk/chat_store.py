"""ChatStore: the two DynamoDB tables that hold conversations and messages.

See docs/DESIGN.md, "Data model and API".

  Conversations  PK user_id (Cognito sub)   SK conversation_id
                 GSI by_updated: PK user_id, SK updated_at (sidebar, newest first)
  Messages       PK conversation_id         SK seq (number)

Both are on-demand and DESTROY, so `cdk destroy` leaves nothing behind. Both have streams
for the search indexer (search_store.py): Conversations NEW_AND_OLD_IMAGES (a REMOVE needs the
old keys, a MODIFY the new title), Messages NEW_IMAGE.
"""
from aws_cdk import RemovalPolicy
from aws_cdk import aws_dynamodb as dynamodb
from aws_cdk import aws_iam as iam
from constructs import Construct


class ChatStore(Construct):
    def __init__(self, scope: Construct, construct_id: str) -> None:
        super().__init__(scope, construct_id)

        self.conversations = dynamodb.Table(
            self,
            "Conversations",
            partition_key=dynamodb.Attribute(name="user_id", type=dynamodb.AttributeType.STRING),
            sort_key=dynamodb.Attribute(name="conversation_id", type=dynamodb.AttributeType.STRING),
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST,
            removal_policy=RemovalPolicy.DESTROY,
            stream=dynamodb.StreamViewType.NEW_AND_OLD_IMAGES,
        )
        self.conversations.add_global_secondary_index(
            index_name="by_updated",
            partition_key=dynamodb.Attribute(name="user_id", type=dynamodb.AttributeType.STRING),
            sort_key=dynamodb.Attribute(name="updated_at", type=dynamodb.AttributeType.NUMBER),
            projection_type=dynamodb.ProjectionType.ALL,
        )

        self.messages = dynamodb.Table(
            self,
            "Messages",
            partition_key=dynamodb.Attribute(name="conversation_id", type=dynamodb.AttributeType.STRING),
            sort_key=dynamodb.Attribute(name="seq", type=dynamodb.AttributeType.NUMBER),
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST,
            removal_policy=RemovalPolicy.DESTROY,
            stream=dynamodb.StreamViewType.NEW_IMAGE,
        )

    def grant_gateway(self, role: iam.IGrantable) -> None:
        self.conversations.grant_read_write_data(role)
        self.messages.grant_read_write_data(role)

    def environment(self) -> dict:
        return {
            "CONVERSATIONS_TABLE": self.conversations.table_name,
            "MESSAGES_TABLE": self.messages.table_name,
        }
