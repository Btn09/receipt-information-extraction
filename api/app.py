"""Fiş okuma servisi.

Çalıştırma:  uvicorn api.app:app
Dokümantasyon: http://127.0.0.1:8000/docs
"""
import io
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from src.cikarim import FisOkuyucu


class Kalem(BaseModel):
    ad: str | None
    adet: str | None
    tutar: str | None
    tutar_sayi: float | None


class Fis(BaseModel):
    yontem: str
    kalemler: list[Kalem]
    ara_toplam: str | None
    vergi: str | None
    toplam: str | None
    nakit: str | None
    para_ustu: str | None
    tutarlilik: dict[str, Any]
    ham: dict[str, Any]
    sure_sn: float


durum = {}


def okuyucu_olustur():
    return FisOkuyucu(os.environ.get("YONTEM", "donut"))


@asynccontextmanager
async def lifespan(app):
    durum["okuyucu"] = okuyucu_olustur()
    yield
    durum.clear()


app = FastAPI(title="Receipt Information Extraction", lifespan=lifespan)


@app.post("/fis", response_model=Fis)
def fis(dosya: UploadFile = File(...)):
    """Fiş fotoğrafından kalemler, toplamlar ve tutarlılık kontrolü."""
    try:
        goruntu = Image.open(io.BytesIO(dosya.file.read())).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(400, "Dosya bir görüntü değil")
    return durum["okuyucu"].oku(goruntu)
