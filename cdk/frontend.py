"""Frontend: the S3 bucket and CloudFront distribution that serve the React SPA, with
`/api/*` (and the optional load-test route `/v1/*`) forwarded to the public ALB.

See docs/DESIGN.md, "AWS infrastructure in CDK".

Built in two steps because of a dependency loop: Cognito's callback URL needs the
CloudFront domain, and the SPA's config.json needs the Cognito ids. So the distribution is
created in __init__, and deploy_site() uploads the build + config.json once Auth exists.
"""
import os

from aws_cdk import Duration, RemovalPolicy
from aws_cdk import aws_cloudfront as cloudfront
from aws_cdk import aws_cloudfront_origins as origins
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_s3_deployment as s3deploy
from constructs import Construct

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "frontend")
DIST_DIR = os.path.join(ROOT, "dist")
PLACEHOLDER_DIR = os.path.join(ROOT, "placeholder")

ORIGIN_VERIFY_HEADER = "X-Origin-Verify"


class Frontend(Construct):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        api_domain_name: str,
        origin_secret: str,
        origin_timeout_s: int,
    ) -> None:
        super().__init__(scope, construct_id)

        self.bucket = s3.Bucket(
            self,
            "SiteBucket",
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            enforce_ssl=True,
            encryption=s3.BucketEncryption.S3_MANAGED,
            removal_policy=RemovalPolicy.DESTROY,
            auto_delete_objects=True,
        )

        api_origin = origins.HttpOrigin(
            api_domain_name,
            protocol_policy=cloudfront.OriginProtocolPolicy.HTTP_ONLY,
            read_timeout=Duration.seconds(origin_timeout_s),
            keepalive_timeout=Duration.seconds(origin_timeout_s),
            custom_headers={ORIGIN_VERIFY_HEADER: origin_secret},
        )
        api_behavior = cloudfront.BehaviorOptions(
            origin=api_origin,
            allowed_methods=cloudfront.AllowedMethods.ALLOW_ALL,
            cache_policy=cloudfront.CachePolicy.CACHING_DISABLED,
            origin_request_policy=cloudfront.OriginRequestPolicy.ALL_VIEWER_EXCEPT_HOST_HEADER,
            viewer_protocol_policy=cloudfront.ViewerProtocolPolicy.HTTPS_ONLY,
            compress=False,  # never buffer the SSE stream
        )

        self.distribution = cloudfront.Distribution(
            self,
            "Cdn",
            comment="Capstone LLM chat app",
            default_root_object="index.html",
            default_behavior=cloudfront.BehaviorOptions(
                origin=origins.S3BucketOrigin.with_origin_access_control(self.bucket),
                viewer_protocol_policy=cloudfront.ViewerProtocolPolicy.REDIRECT_TO_HTTPS,
                cache_policy=cloudfront.CachePolicy.CACHING_OPTIMIZED,
            ),
            additional_behaviors={"/api/*": api_behavior, "/v1/*": api_behavior},
            # Client-side routes (/c/<id>, /callback) are not objects in S3. With OAC a missing
            # key comes back as 403, so map 403 and 404 to the SPA shell.
            error_responses=[
                cloudfront.ErrorResponse(
                    http_status=status,
                    response_http_status=200,
                    response_page_path="/index.html",
                    ttl=Duration.seconds(0),
                )
                for status in (403, 404)
            ],
            price_class=cloudfront.PriceClass.PRICE_CLASS_100,
        )
        self.url = "https://" + self.distribution.distribution_domain_name

    def deploy_site(self, config: dict) -> None:
        """Upload the built SPA (frontend/dist) plus a config.json filled from deploy-time
        values, so one build works in every deployment. Without a build, a placeholder page."""
        site_dir = DIST_DIR if os.path.isfile(os.path.join(DIST_DIR, "index.html")) else PLACEHOLDER_DIR
        s3deploy.BucketDeployment(
            self,
            "DeploySite",
            destination_bucket=self.bucket,
            sources=[
                s3deploy.Source.asset(site_dir),
                s3deploy.Source.json_data("config.json", config),
            ],
            distribution=self.distribution,
            distribution_paths=["/index.html", "/config.json"],
            memory_limit=512,
        )
