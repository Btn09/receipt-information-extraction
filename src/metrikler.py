"""Çıkarılan bilginin doğruluğu.

Alan F1: tahmin ve etiket JSON'ları (alan yolu, değer) çiftlerine açılıyor, ortak çift sayısına göre kesinlik ve
duyarlılık hesaplanıyor. Liste sırası önemsenmiyor (ürünlerin sırası farklı olabilir).
Sayısal görünen değerlerde yalnızca rakamlar karşılaştırılıyor ("25,000" ile "25.000" aynı); metinlerde boşluklar
ve büyük-küçük harf normalleştiriliyor.

Temel alanlar: tüm yöntemlerin çıkarmaya çalıştığı ortak alanlar (sıfır eğitimli model CORD'un bütün alan adlarını
bilmediği için karşılaştırma bunlar üzerinden yapılıyor).
"""
import re
from collections import Counter

TEMEL_ALANLAR = {"menu.nm", "menu.cnt", "menu.price", "sub_total.subtotal_price", "sub_total.tax_price",
                 "total.total_price", "total.cashprice", "total.changeprice"}


def normal(deger):
    s = re.sub(r"\s+", " ", str(deger)).strip().lower()
    rakam = re.sub(r"\D", "", s)
    # Sayı gibi görünüyorsa (rakam ve ayraçlardan oluşuyorsa) sadece rakamlar
    if rakam and re.fullmatch(r"[\d.,\s-]*(rp\.?|x)?[\d.,\s-]*", s):
        return rakam
    return s


def duzlestir(veri, yol=""):
    """{'menu': [{'nm': 'Kopi', 'price': '25,000'}]} -> [('menu.nm', 'kopi'), ('menu.price', '25000')]"""
    ciftler = []
    if isinstance(veri, dict):
        for k, v in veri.items():
            ciftler += duzlestir(v, f"{yol}.{k}" if yol else k)
    elif isinstance(veri, list):
        for v in veri:
            ciftler += duzlestir(v, yol)
    elif veri not in (None, ""):
        ciftler.append((yol, normal(veri)))
    return ciftler


def alan_f1(tahminler, etiketler, alanlar=None):
    """Tüm fişler üzerinden toplanmış (mikro) kesinlik, duyarlılık, F1."""
    ortak = t_top = e_top = 0
    for t, e in zip(tahminler, etiketler):
        tc, ec = Counter(duzlestir(t)), Counter(duzlestir(e))
        if alanlar is not None:
            tc = Counter({k: v for k, v in tc.items() if k[0] in alanlar})
            ec = Counter({k: v for k, v in ec.items() if k[0] in alanlar})
        ortak += sum((tc & ec).values())
        t_top += sum(tc.values())
        e_top += sum(ec.values())
    kesinlik = ortak / t_top if t_top else 0.0
    duyarlilik = ortak / e_top if e_top else 0.0
    f1 = 2 * kesinlik * duyarlilik / (kesinlik + duyarlilik) if kesinlik + duyarlilik else 0.0
    return {"kesinlik": kesinlik, "duyarlilik": duyarlilik, "f1": f1}


def toplam_degeri(veri):
    t = veri.get("total") if isinstance(veri, dict) else None
    if isinstance(t, list):
        t = t[0] if t else None
    return normal(t.get("total_price", "")) if isinstance(t, dict) else ""


def toplam_dogrulugu(tahminler, etiketler):
    """İş açısından en önemli alan: fişin toplam tutarı doğru okundu mu? (Etiketinde toplam olan fişler)"""
    ciftler = [(toplam_degeri(t), toplam_degeri(e)) for t, e in zip(tahminler, etiketler) if toplam_degeri(e)]
    return sum(t == e for t, e in ciftler) / len(ciftler), len(ciftler)


def alan_bazinda(tahminler, etiketler, alanlar=sorted(TEMEL_ALANLAR)):
    return {a: alan_f1(tahminler, etiketler, {a})["f1"] for a in alanlar}
