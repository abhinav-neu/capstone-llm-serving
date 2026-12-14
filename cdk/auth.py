"""Auth: Cognito user pool, a public app client (authorization code + PKCE), and the
Cognito-hosted sign-in domain. See docs/DESIGN.md, "Functional requirements".
"""
from aws_cdk import Duration, RemovalPolicy, Stack
from aws_cdk import aws_cognito as cognito
from constructs import Construct

LOCAL_DEV_URL = "http://localhost:5173"


class Auth(Construct):
    def __init__(self, scope: Construct, construct_id: str, *, app_url: str, domain_prefix: str) -> None:
        super().__init__(scope, construct_id)

        self.user_pool = cognito.UserPool(
            self,
            "UserPool",
            self_sign_up_enabled=True,
            sign_in_aliases=cognito.SignInAliases(email=True),
            auto_verify=cognito.AutoVerifiedAttrs(email=True),
            standard_attributes=cognito.StandardAttributes(
                email=cognito.StandardAttribute(required=True, mutable=True)
            ),
            password_policy=cognito.PasswordPolicy(
                min_length=8, require_digits=True, require_lowercase=True,
                require_uppercase=False, require_symbols=False,
            ),
            account_recovery=cognito.AccountRecovery.EMAIL_ONLY,
            removal_policy=RemovalPolicy.DESTROY,
        )

        self.domain = self.user_pool.add_domain(
            "Domain",
            cognito_domain=cognito.CognitoDomainOptions(domain_prefix=domain_prefix),
        )

        self.client = self.user_pool.add_client(
            "WebClient",
            generate_secret=False,
            auth_flows=cognito.AuthFlow(user_srp=True),
            o_auth=cognito.OAuthSettings(
                flows=cognito.OAuthFlows(authorization_code_grant=True),
                scopes=[cognito.OAuthScope.OPENID, cognito.OAuthScope.EMAIL, cognito.OAuthScope.PROFILE],
                callback_urls=[app_url + "/callback", LOCAL_DEV_URL + "/callback"],
                logout_urls=[app_url + "/", LOCAL_DEV_URL + "/"],
            ),
            supported_identity_providers=[cognito.UserPoolClientIdentityProvider.COGNITO],
            access_token_validity=Duration.hours(1),
            id_token_validity=Duration.hours(1),
            refresh_token_validity=Duration.days(7),
            prevent_user_existence_errors=True,
        )

        region = Stack.of(self).region
        self.issuer = "https://cognito-idp.{}.amazonaws.com/{}".format(region, self.user_pool.user_pool_id)
        self.domain_url = "https://{}.auth.{}.amazoncognito.com".format(domain_prefix, region)

    def gateway_environment(self) -> dict:
        return {
            "AUTH_MODE": "cognito",
            "COGNITO_ISSUER": self.issuer,
            "COGNITO_CLIENT_ID": self.client.user_pool_client_id,
        }

    def frontend_config(self) -> dict:
        return {
            "authMode": "cognito",
            "authority": self.issuer,
            "clientId": self.client.user_pool_client_id,
            "cognitoDomain": self.domain_url,
        }
