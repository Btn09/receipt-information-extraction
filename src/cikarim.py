"""Model çıktısını standart bir yapıya çevirme ve tutarlılık kontrolü. API ve demo bunu kullanıyor."""
import os
import re
import time
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent  # veri.py'yi (pandas) içe aktarmamak için burada
MODEL_YOLU = os.environ.get("MODEL_YOLU", str(KOK / "models" / "donut-cord"))
YEDEK_MODEL = "naver-clova-ix/donut-base-finetuned-cord-v2"


def sayi_coz(metin):
    """'60.000' -> 60000, '1,250.50' -> 1250.5, 'Rp 25,000' -> 25000. Okunamazsa None.
    Son ayraçtan sonra tam 2 rakam varsa kuruş kabul ediliyor."""
    if metin is None:
        return None
    s = re.sub(r"[^\d.,-]", "", str(metin))
    if not re.search(r"\d", s):
        return None
    eksi = s.startswith("-")
    eslesme = re.search(r"[.,](\d{2})$", s)
    if eslesme and len(re.sub(r"\D", "", s)) > 2:
        tam, kurus = re.sub(r"\D", "", s[: eslesme.start()]), eslesme.group(1)
        deger = float(f"{tam or 0}.{kurus}")
    else:
        deger = float(re.sub(r"\D", "", s))
    return -deger if eksi else deger


def _ilk(v):
    return v[0] if isinstance(v, list) and v else v if isinstance(v, dict) else {}


def standartlastir(ham):
    """CORD biçimindeki ham çıktıyı (ör. menu tek kalemse sözlük, çoksa liste) sade bir yapıya çevirir."""
    menu = ham.get("menu", []) if isinstance(ham, dict) else []
    menu = [menu] if isinstance(menu, dict) else [m for m in menu if isinstance(m, dict)]
    ara, toplam = _ilk(ham.get("sub_total", {})), _ilk(ham.get("total", {}))
    kalemler = [{"ad": m.get("nm"), "adet": m.get("cnt"), "tutar": m.get("price"),
                 "tutar_sayi": sayi_coz(m.get("price"))} for m in menu]
    return {
        "kalemler": kalemler,
        "ara_toplam": ara.get("subtotal_price"), "vergi": ara.get("tax_price"),
        "toplam": toplam.get("total_price"), "nakit": toplam.get("cashprice"),
        "para_ustu": toplam.get("changeprice"),
    }


def tutarlilik(fis, tolerans=0.01):
    """Kalemlerin toplamı ara toplamla (yoksa toplamla) tutuyor mu? Tutmuyorsa okuma hatası olabilir, insana gönder."""
    tutarlar = [k["tutar_sayi"] for k in fis["kalemler"] if k["tutar_sayi"] is not None]
    hedef = sayi_coz(fis["ara_toplam"]) or sayi_coz(fis["toplam"])
    if not tutarlar or not hedef:
        return {"durum": "kontrol_edilemedi", "kalem_toplami": sum(tutarlar) if tutarlar else None, "hedef": hedef}
    fark = abs(sum(tutarlar) - hedef)
    return {"durum": "tutarli" if fark <= tolerans * abs(hedef) else "elle_kontrol",
            "kalem_toplami": sum(tutarlar), "hedef": hedef}


class FisOkuyucu:
    def __init__(self, yontem="donut"):
        self.yontem = yontem
        if yontem == "vlm":
            from .vlm import VLMCikarici
            self.cikarici = VLMCikarici()
        else:
            from .donut import DonutCikarici
            yol = MODEL_YOLU if Path(MODEL_YOLU).exists() else YEDEK_MODEL
            self.cikarici = DonutCikarici(yol)
            self.model_yolu = yol

    def oku(self, goruntu):
        bas = time.time()
        ham = self.cikarici.cikar([goruntu])[0]
        fis = standartlastir(ham)
        return {"yontem": self.yontem, **fis, "tutarlilik": tutarlilik(fis), "ham": ham,
                "sure_sn": round(time.time() - bas, 2)}
