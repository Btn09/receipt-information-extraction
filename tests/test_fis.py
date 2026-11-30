import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import api.app as uygulama
from src.cikarim import sayi_coz, standartlastir, tutarlilik
from src.donut import json2token
from src.metrikler import alan_f1, duzlestir, normal, toplam_dogrulugu

ETIKET = {"menu": [{"nm": "Kopi Susu", "cnt": "2", "price": "50,000"}, {"nm": "Roti", "cnt": "1", "price": "10,000"}],
          "sub_total": {"subtotal_price": "60,000"}, "total": {"total_price": "60,000", "cashprice": "100,000",
                                                                 "changeprice": "40,000"}}


@pytest.mark.parametrize("metin, beklenen", [("60.000", 60000), ("Rp 25,000", 25000), ("1,250.50", 1250.5),
                                             ("-5.000", -5000), ("12,00", 12), ("yok", None), (None, None)])
def test_sayi_coz(metin, beklenen):
    assert sayi_coz(metin) == beklenen


def test_normal_sayilarda_ayraci_onemsemiyor():
    assert normal("Rp 25.000") == normal("25,000") == "25000"
    assert normal("  Kopi   SUSU ") == "kopi susu"


def test_duzlestir_tek_kalem_sozluk_ya_da_liste():
    assert duzlestir({"menu": {"nm": "A"}}) == duzlestir({"menu": [{"nm": "A"}]}) == [("menu.nm", "a")]


def test_alan_f1_sira_onemsiz():
    karisik = dict(ETIKET, menu=list(reversed(ETIKET["menu"])))
    assert alan_f1([karisik], [ETIKET])["f1"] == 1.0
    eksik = dict(ETIKET, total={"total_price": "60,000"})
    s = alan_f1([eksik], [ETIKET])
    assert s["kesinlik"] == 1.0 and s["duyarlilik"] < 1.0


def test_toplam_dogrulugu():
    assert toplam_dogrulugu([dict(ETIKET, total={"total_price": "Rp 60.000"})], [ETIKET]) == (1.0, 1)
    assert toplam_dogrulugu([dict(ETIKET, total={"total_price": "6,000"})], [ETIKET]) == (0.0, 1)


def test_json2token_anahtarlari_topluyor():
    anahtarlar = set()
    dizi = json2token({"menu": [{"nm": "A"}, {"nm": "B"}]}, anahtarlar)
    assert dizi == "<s_menu><s_nm>A</s_nm><sep/><s_nm>B</s_nm></s_menu>"
    assert {"<s_menu>", "</s_menu>", "<s_nm>", "</s_nm>"} == anahtarlar


def test_tutarlilik():
    fis = standartlastir(ETIKET)
    assert fis["kalemler"][0]["tutar_sayi"] == 50000
    assert tutarlilik(fis)["durum"] == "tutarli"
    hatali = standartlastir(dict(ETIKET, menu=[{"nm": "Kopi", "price": "5,000"}]))
    assert tutarlilik(hatali)["durum"] == "elle_kontrol"
    assert tutarlilik(standartlastir({}))["durum"] == "kontrol_edilemedi"


class SahteOkuyucu:
    def oku(self, goruntu):
        fis = standartlastir(ETIKET)
        return {"yontem": "sahte", **fis, "tutarlilik": tutarlilik(fis), "ham": ETIKET, "sure_sn": 0.1}


def png():
    tampon = io.BytesIO()
    Image.new("RGB", (60, 90), "white").save(tampon, format="PNG")
    return tampon.getvalue()


def test_api(monkeypatch):
    monkeypatch.setattr(uygulama, "okuyucu_olustur", lambda: SahteOkuyucu())
    with TestClient(uygulama.app) as c:
        r = c.post("/fis", files={"dosya": ("fis.png", png(), "image/png")}).json()
        assert r["toplam"] == "60,000" and len(r["kalemler"]) == 2 and r["tutarlilik"]["durum"] == "tutarli"
        assert c.post("/fis", files={"dosya": ("a.txt", b"metin", "text/plain")}).status_code == 400
