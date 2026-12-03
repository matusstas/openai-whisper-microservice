import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

# auto_error=False so the check can be switched off when no API key is configured
bearer_scheme = HTTPBearer(auto_error=False, description="API key sent as `Authorization: Bearer <key>`")
api_key_scheme = APIKeyHeader(name="X-API-Key", auto_error=False, description="API key sent in the X-API-Key header")


async def require_api_key(
    request: Request,
    bearer: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    api_key: Annotated[str | None, Depends(api_key_scheme)],
) -> None:
    """Reject the request unless it carries the configured API key. No-op when API_KEY is not set."""
    expected: str | None = request.app.state.settings.api_key
    if not expected:
        return

    provided = bearer.credentials if bearer else api_key
    if not provided or not secrets.compare_digest(provided.encode(), expected.encode()):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
