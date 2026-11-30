"""CORD v2: Endonezya'dan 1.000 market ve restoran fişi (800 eğitim, 100 doğrulama, 100 test).
Her fiş için ürünler (ad, adet, fiyat), ara toplam, vergi, toplam, ödenen nakit, para üstü gibi alanlar etiketli."""
import io
import json
from pathlib import Path

import pandas as pd
from PIL import Image

KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "data" / "cord-v2" / "data"


def oku(bolum):
    """bolum: train, validation, test. (PIL görüntü, etiket sözlüğü) listesi döndürür."""
    dosyalar = sorted(VERI.glob(f"{bolum}-*.parquet"))
    if not dosyalar:
        raise FileNotFoundError(f"{VERI} altında {bolum} parquet dosyası yok")
    df = pd.concat(pd.read_parquet(d) for d in dosyalar)
    return [(Image.open(io.BytesIO(g["bytes"])).convert("RGB"), json.loads(e)["gt_parse"])
            for g, e in zip(df["image"], df["ground_truth"])]
