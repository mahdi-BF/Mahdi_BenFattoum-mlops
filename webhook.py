
import os
import hmac
import hashlib

import httpx
from fastapi import FastAPI, Request, HTTPException

app = FastAPI()

# Configuration
WEBHOOK_SECRET = os.getenv("GITHUB_WEBHOOK_SECRET", "")
PREFECT_API_URL = os.getenv(
    "PREFECT_API_URL",
    "http://127.0.0.1:4200/api"
)

DEPLOYMENT_ID = "0a9dc25b-fd20-4365-b856-47f9a4b38f53"


@app.get("/")
async def home():
    return {"message": "GitHub Webhook is running"}


@app.post("/webhook")
async def github_webhook(request: Request):

    # 1. Vérifier la signature HMAC
    signature = request.headers.get("X-Hub-Signature-256")

    if not WEBHOOK_SECRET or not signature:
        raise HTTPException(status_code=401, detail="Missing secret or signature")

    body = await request.body()

    expected_signature = "sha256=" + hmac.new(
        WEBHOOK_SECRET.encode(),
        body,
        hashlib.sha256
    ).hexdigest()

    if not hmac.compare_digest(expected_signature, signature):
        raise HTTPException(status_code=401, detail="Invalid signature")

    # 2. Vérifier l'événement GitHub
    event = request.headers.get("X-GitHub-Event")

    if event != "push":
        return {"message": "Event ignored"}

    # 3. Vérifier la branche main
    payload = await request.json()

    if payload.get("ref") != "refs/heads/main":
        return {"message": "Push ignored: not main branch"}

    # 4. Déclencher Prefect
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{PREFECT_API_URL}/deployments/{DEPLOYMENT_ID}/create_flow_run",
            json={}
        )

    if response.status_code not in (200, 201):
        raise HTTPException(
            status_code=502,
            detail=f"Prefect error: {response.text}"
        )

    return {
        "message": "Pipeline triggered successfully",
        "deployment_id": DEPLOYMENT_ID
    }
