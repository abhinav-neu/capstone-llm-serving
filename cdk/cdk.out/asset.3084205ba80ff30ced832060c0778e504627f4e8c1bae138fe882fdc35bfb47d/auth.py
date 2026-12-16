"""Who is calling: verify the Cognito access token on every /api/* request.

AUTH_MODE=cognito (deployed): the bearer token must be a Cognito ACCESS token signed by the
pool's JWKS, with the right issuer, token_use=access, our client_id, and not expired. The
user id is the token's `sub`; any user_id in a request body is ignored.

AUTH_MODE=off (local development only): every caller is the same fixed user, so the UI and
the API can be run without Cognito.
"""
import os
from dataclasses import dataclass
from typing import Optional

import jwt
from fastapi import Header, HTTPException

AUTH_MODE = os.environ.get("AUTH_MODE", "off")
COGNITO_ISSUER = os.environ.get("COGNITO_ISSUER", "")
COGNITO_CLIENT_ID = os.environ.get("COGNITO_CLIENT_ID", "")
LOCAL_USER_ID = os.environ.get("LOCAL_USER_ID", "local-dev-user")


@dataclass(frozen=True)
class User:
    user_id: str
    username: str


class CognitoVerifier:
    def __init__(self, issuer: str, client_id: str):
        self.issuer = issuer
        self.client_id = client_id
        # PyJWKClient caches the key set and refetches on an unknown kid (key rotation).
        self.jwks = jwt.PyJWKClient(issuer + "/.well-known/jwks.json", cache_keys=True, lifespan=3600)

    def verify(self, token: str) -> User:
        try:
            key = self.jwks.get_signing_key_from_jwt(token).key
            claims = jwt.decode(
                token,
                key,
                algorithms=["RS256"],
                issuer=self.issuer,
                options={"require": ["exp", "iss", "sub", "token_use"], "verify_aud": False},
                leeway=30,
            )
        except jwt.PyJWTError as exc:
            raise HTTPException(status_code=401, detail="invalid token: {}".format(type(exc).__name__))
        # Access tokens carry client_id instead of aud.
        if claims.get("token_use") != "access":
            raise HTTPException(status_code=401, detail="not an access token")
        if claims.get("client_id") != self.client_id:
            raise HTTPException(status_code=401, detail="token issued to another client")
        return User(user_id=claims["sub"], username=claims.get("username", claims["sub"]))


_verifier: Optional[CognitoVerifier] = None


def _get_verifier() -> CognitoVerifier:
    global _verifier
    if _verifier is None:
        if not COGNITO_ISSUER or not COGNITO_CLIENT_ID:
            raise RuntimeError("AUTH_MODE=cognito needs COGNITO_ISSUER and COGNITO_CLIENT_ID")
        _verifier = CognitoVerifier(COGNITO_ISSUER, COGNITO_CLIENT_ID)
    return _verifier


async def current_user(authorization: Optional[str] = Header(default=None)) -> User:
    """FastAPI dependency for every authenticated route."""
    if AUTH_MODE == "off":
        return User(user_id=LOCAL_USER_ID, username="local")
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    token = authorization.split(" ", 1)[1].strip()
    # JWKS fetch is blocking I/O but happens about once an hour; verification itself is CPU.
    return _get_verifier().verify(token)
