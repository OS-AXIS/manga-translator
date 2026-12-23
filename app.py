"""Serveur web. Lancement : python app.py"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent
VENV = ROOT / ".venv"
if VENV.exists() and Path(sys.prefix) != VENV:  # `python app.py` suffit, sans activer l'environnement
    os.execv(VENV / "bin/python", [str(VENV / "bin/python"), *sys.argv])
print("Démarrage, une à deux minutes…", flush=True)

import logging
import secrets
import subprocess
from typing import Annotated, Literal

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

import pages
import pipeline
from translate import connected

PORT = 8000
TOKEN = secrets.token_urlsafe(16)
os.environ.pop("ANTHROPIC_API_KEY", None)  # Claude Code la facturerait au lieu d'utiliser l'abonnement

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/fonts", StaticFiles(directory=ROOT / "fonts"))


@app.middleware("http")
async def guard(request, call_next):
    """L'adresse du serveur est publique : rien n'est servi sans le jeton affiché au démarrage."""
    given = request.query_params.get("token")
    if not secrets.compare_digest((given or request.cookies.get("token", "")).encode(), TOKEN.encode()):
        return JSONResponse({"detail": "Accès refusé : ouvre l'adresse complète affichée au démarrage du serveur."}, 401)
    if given:
        response = RedirectResponse("/")
        # lax et non strict : le lien est souvent cliqué depuis le terminal web de Vast.ai, donc depuis un autre site
        response.set_cookie("token", TOKEN, max_age=30 * 86400, httponly=True, secure=True, samesite="lax")
        return response
    return await call_next(request)


@app.get("/")
def home():
    return FileResponse(ROOT / "static/index.html")


@app.post("/jobs")
def create(key: Annotated[str, Form()] = "", url: Annotated[str, Form()] = "",
           layout: Annotated[Literal["auto", "manga", "webtoon"], Form()] = "auto",
           files: Annotated[list[UploadFile], File()] = []):
    key = key.strip()
    if not key and not connected():
        raise HTTPException(400, "Colle une clé API, ou connecte ton abonnement en tapant « claude auth login » "
                                 "dans le terminal du serveur.")
    # un dossier entier peut contenir autre chose que des planches
    uploads = [(f.filename, f.file.read()) for f in files if (f.content_type or "").startswith("image/")]
    if not uploads and not url.strip():
        raise HTTPException(400, "Colle l'adresse d'un chapitre ou choisis des images.")
    job = pipeline.Job(key, url.strip(), uploads, layout)
    pipeline.submit(job)
    return {"id": job.id}


def find(id):
    if id not in pipeline.jobs:
        raise HTTPException(404, "Ce chapitre n'est plus en mémoire (le serveur a redémarré).")
    return pipeline.jobs[id]


@app.get("/jobs/{id}")
def status(id: str):
    job = find(id)
    return {k: getattr(job, k) for k in ("state", "step", "done", "total", "webtoon", "rtl", "pages", "error", "resume")}


@app.get("/jobs/{id}/{n}.jpg")
def page(id: str, n: int):
    job = find(id)
    if not 0 <= n < len(job.pages) or not job.pages[n]["ready"]:
        raise HTTPException(404)
    return FileResponse(job.file(n), headers={"Cache-Control": "private, max-age=86400, immutable"})


@app.get("/jobs/{id}/chapitre.{kind}")
def download(id: str, kind: Literal["zip", "pdf"]):
    job = find(id)
    if job.state != "fini":
        raise HTTPException(409, "Le chapitre n'est pas terminé.")
    target = pipeline.DATA / job.id / f"chapitre.{kind}"
    if not target.exists():
        partial = target.with_name(secrets.token_hex(4) + target.suffix)  # un double clic ne sert pas un fichier tronqué
        pages.export([job.file(n) for n in range(len(job.pages))], partial)
        partial.rename(target)
    return FileResponse(target, filename=target.name)


def certificate():
    """Certificat auto-signé : la clé API ne circule jamais en clair entre le Chromebook et le serveur."""
    cert, key = pipeline.DATA / "cert.pem", pipeline.DATA / "key.pem"
    if not cert.exists():
        pipeline.DATA.mkdir(exist_ok=True)
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "3650", "-subj",
                        "/CN=manga", "-keyout", key, "-out", cert], check=True, capture_output=True)
        key.chmod(0o600)
    return {"ssl_certfile": cert, "ssl_keyfile": key}


def address():
    """Adresse publique : Vast.ai attribue un port externe, connu du premier processus du conteneur."""
    env = dict(os.environ)
    try:
        env |= dict(line.split("=", 1) for line in Path("/proc/1/environ").read_text().split("\0") if "=" in line)
    except OSError:
        pass
    return f"https://{env.get('PUBLIC_IPADDR', 'IP_DU_SERVEUR')}:{env.get(f'VAST_TCP_PORT_{PORT}', PORT)}/?token={TOKEN}"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx2").setLevel(logging.WARNING)  # le SDK Anthropic y note chaque requête
    # affichée en dernier : le chargement des modèles la noierait sous des avertissements sans objet
    pipeline.start(lambda: print(f"\n  Ouvre cette adresse sur le Chromebook :\n\n    {address()}\n", flush=True))
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning", **certificate())
    os._exit(0)  # sinon Ctrl+C attendrait les planches en cours, jusqu'à 5 heures si une limite est atteinte
