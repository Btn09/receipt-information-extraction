"""Yöntemleri CORD test setinde (100 fiş) karşılaştırır.

Çalıştırma:  python -m src.degerlendir --yontemler vlm donut_yayinlanan donut_benim
"""
import argparse
import json
import time

import torch

from .metrikler import TEMEL_ALANLAR, alan_bazinda, alan_f1, toplam_dogrulugu
from .veri import KOK, oku

SONUC = KOK / "degerlendirme"
YONTEMLER = {
    "vlm": "Qwen2.5-VL 7B (sıfır eğitim)",
    "donut_yayinlanan": "Donut, yayınlanan CORD modeli",
    "donut_benim": "Donut, kendi ince ayarım",
}


def cikarici_olustur(ad):
    if ad == "vlm":
        from .vlm import VLMCikarici
        return VLMCikarici(), 1
    from .donut import DonutCikarici
    yol = "naver-clova-ix/donut-base-finetuned-cord-v2" if ad == "donut_yayinlanan" else KOK / "models" / "donut-cord"
    return DonutCikarici(yol), 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yontemler", nargs="+", default=list(YONTEMLER))
    args = ap.parse_args()
    test = oku("test")
    etiketler = [e for _, e in test]
    ozet_dosyasi = SONUC / "ozet.json"
    ozet = json.loads(ozet_dosyasi.read_text(encoding="utf-8")) if ozet_dosyasi.exists() else {}

    for ad in args.yontemler:
        cikarici, grup = cikarici_olustur(ad)
        cikarici.cikar([test[0][0]])  # ısınma
        tahminler, bas = [], time.time()
        for i in range(0, len(test), grup):
            tahminler += cikarici.cikar([g for g, _ in test[i:i + grup]])
        sure = (time.time() - bas) / len(test)
        dogru, n = toplam_dogrulugu(tahminler, etiketler)
        ozet[YONTEMLER[ad]] = {
            "temel_alanlar": alan_f1(tahminler, etiketler, TEMEL_ALANLAR),
            "tum_alanlar": alan_f1(tahminler, etiketler),
            "toplam_tutar_dogrulugu": dogru, "toplamli_fis": n,
            "alan_bazinda_f1": alan_bazinda(tahminler, etiketler),
            "sn_fis": round(sure, 2),
        }
        (SONUC / f"tahminler_{ad}.json").write_text(json.dumps(tahminler, ensure_ascii=False, indent=1),
                                                    encoding="utf-8")
        o = ozet[YONTEMLER[ad]]
        print(f"{YONTEMLER[ad]:32s} temel F1 {o['temel_alanlar']['f1']:.3f} | tüm F1 {o['tum_alanlar']['f1']:.3f} | "
              f"toplam doğru %{dogru * 100:.0f} ({n} fiş) | {sure:.2f} sn/fiş", flush=True)
        ozet_dosyasi.write_text(json.dumps(ozet, ensure_ascii=False, indent=2), encoding="utf-8")
        del cikarici
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
