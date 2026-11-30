"""Sıfır eğitim: genel amaçlı görsel dil modeline (Qwen2.5-VL 7B, Ollama) fişi gösterip JSON istemek."""
import base64
import io
import json
import os

import requests

OLLAMA = os.environ.get("OLLAMA_ADRES", "http://localhost:11434")

ISTEM = """Bu bir market/restoran fişinin fotoğrafı. Fişteki bilgileri aşağıdaki JSON yapısında çıkar.

{"menu": [{"nm": "ürün adı", "cnt": "adet", "price": "satır tutarı"}],
 "sub_total": {"subtotal_price": "ara toplam", "tax_price": "vergi"},
 "total": {"total_price": "toplam", "cashprice": "ödenen nakit", "changeprice": "para üstü"}}

Kurallar:
- Değerleri fişte yazıldığı gibi aynen yaz (sayıların ayraçları dahil), çevirme ya da hesaplama yapma.
- Fişte olmayan alanları hiç ekleme.
- Sadece JSON döndür."""


def goruntu_base64(goruntu, en_uzun=1280):
    g = goruntu.copy()
    g.thumbnail((en_uzun, en_uzun))
    tampon = io.BytesIO()
    g.save(tampon, format="JPEG", quality=90)
    return base64.b64encode(tampon.getvalue()).decode()


class VLMCikarici:
    def __init__(self, model="qwen2.5vl:7b", zaman_asimi=180):
        self.model = model
        self.zaman_asimi = zaman_asimi

    def cikar(self, goruntuler):
        sonuc = []
        for g in goruntuler:
            govde = {"model": self.model, "stream": False, "format": "json",
                     "options": {"temperature": 0, "num_ctx": 8192},
                     "messages": [{"role": "user", "content": ISTEM, "images": [goruntu_base64(g)]}]}
            r = requests.post(f"{OLLAMA}/api/chat", json=govde, timeout=self.zaman_asimi)
            r.raise_for_status()
            try:
                sonuc.append(json.loads(r.json()["message"]["content"]))
            except json.JSONDecodeError:
                sonuc.append({})
        return sonuc
