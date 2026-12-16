"""Optional local access token with HttpOnly dashboard sessions."""

import hashlib
import hmac
import os
import secrets
import time

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel

COOKIE = "visionstress_session"
SESSION_SECONDS = 12 * 60 * 60
ALLOWED_ORIGINS = {
    "http://localhost:5173", "http://127.0.0.1:5173",
    "http://localhost:8000", "http://127.0.0.1:8000",
}


class LoginInput(BaseModel):
    token: str


def install_auth(app: FastAPI):
    token = os.getenv("VISIONSTRESS_API_TOKEN", "")
    if token and len(token) < 32:
        raise ValueError("VISIONSTRESS_API_TOKEN must contain at least 32 characters")
    signing_key = hashlib.sha256(("visionstress-session:" + token).encode()).digest()
    secure_cookie = os.getenv("VISIONSTRESS_COOKIE_SECURE", "0") == "1"

    def valid_session(value: str | None) -> bool:
        if not value or not token:
            return False
        try:
            expiry, nonce, signature = value.split(":", 2)
            if int(expiry) < time.time():
                return False
            expected = hmac.new(signing_key, f"{expiry}:{nonce}".encode(), hashlib.sha256).hexdigest()
            return hmac.compare_digest(signature, expected)
        except (ValueError, TypeError):
            return False

    def valid_bearer(value: str | None) -> bool:
        scheme, _, credential = (value or "").partition(" ")
        return scheme.lower() == "bearer" and hmac.compare_digest(credential, token)

    @app.middleware("http")
    async def require_token(request: Request, call_next):
        if not token or not request.url.path.startswith("/api/") or request.url.path in {"/api/health", "/api/session"} or request.method == "OPTIONS":
            return await call_next(request)
        origin = request.headers.get("origin")
        if origin and origin not in ALLOWED_ORIGINS:
            return JSONResponse({"detail": "Origin not allowed"}, status_code=403)
        if valid_bearer(request.headers.get("authorization")) or valid_session(request.cookies.get(COOKIE)):
            return await call_next(request)
        return JSONResponse({"detail": "Authentication required"}, status_code=401, headers={"WWW-Authenticate": "Bearer"})

    @app.get("/api/session")
    def session(request: Request):
        return {"required": bool(token), "authenticated": not token or valid_session(request.cookies.get(COOKIE)) or valid_bearer(request.headers.get("authorization"))}

    @app.post("/api/session")
    def login(body: LoginInput, request: Request, response: Response):
        origin = request.headers.get("origin")
        if origin and origin not in ALLOWED_ORIGINS:
            return JSONResponse({"detail": "Origin not allowed"}, status_code=403)
        if not token or not hmac.compare_digest(body.token, token):
            return JSONResponse({"detail": "Invalid access token"}, status_code=401)
        expiry = str(int(time.time()) + SESSION_SECONDS)
        nonce = secrets.token_hex(16)
        signature = hmac.new(signing_key, f"{expiry}:{nonce}".encode(), hashlib.sha256).hexdigest()
        response.set_cookie(COOKIE, f"{expiry}:{nonce}:{signature}", max_age=SESSION_SECONDS, httponly=True, secure=secure_cookie, samesite="strict", path="/api")
        return {"required": True, "authenticated": True}

    @app.delete("/api/session")
    def logout(response: Response):
        response.delete_cookie(COOKIE, path="/api")
        return {"required": bool(token), "authenticated": not token}
