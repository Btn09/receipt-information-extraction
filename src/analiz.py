"""Tutarlılık kontrolünün değeri ve grafikler.

Soru: "Kalemlerin toplamı fişteki tutarla tutmuyorsa insana gönder" kuralı hatalı okunan fişleri yakalıyor mu,
ve insana ne kadar iş çıkarıyor?

Çalıştırma:  python -m src.analiz   (önce python -m src.degerlendir)
"""
import json

import matplotlib
import numpy as np
import pandas as pd

from .cikarim import standartlastir, tutarlilik
from .degerlendir import YONTEMLER
from .metrikler import TEMEL_ALANLAR, alan_f1, toplam_degeri
from .veri import KOK, oku

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SONUC = KOK / "degerlendirme"


def tutarlilik_analizi(tahminler, etiketler):
    satirlar = []
    for t, e in zip(tahminler, etiketler):
        hatasiz = alan_f1([t], [e], TEMEL_ALANLAR)["f1"] == 1.0
        toplam_yanlis = bool(toplam_degeri(e)) and toplam_degeri(t) != toplam_degeri(e)
        satirlar.append({"isaretli": tutarlilik(standartlastir(t))["durum"] == "elle_kontrol",
                         "hatasiz": hatasiz, "toplam_yanlis": toplam_yanlis})
    d = pd.DataFrame(satirlar)
    hatali = ~d.hatasiz
    return {
        "isaretlenen_oran": float(d.isaretli.mean()),
        "hatali_fis_orani": float(hatali.mean()),
        "hatalilarin_yakalanan_orani": float(d.isaretli[hatali].mean()) if hatali.any() else None,
        "toplami_yanlislarin_yakalanan_orani": float(d.isaretli[d.toplam_yanlis].mean()) if d.toplam_yanlis.any() else None,
        "isaretlilerde_gercek_hata": float(hatali[d.isaretli].mean()) if d.isaretli.any() else None,
        "isaretsizlerde_hata": float(hatali[~d.isaretli].mean()),
    }


def main():
    etiketler = [e for _, e in oku("test")]
    ozet = json.loads((SONUC / "ozet.json").read_text(encoding="utf-8"))
    analiz = {}
    for kod, ad in YONTEMLER.items():
        tahminler = json.loads((SONUC / f"tahminler_{kod}.json").read_text(encoding="utf-8"))
        analiz[ad] = tutarlilik_analizi(tahminler, etiketler)
        print(ad, {k: round(v, 3) if v is not None else None for k, v in analiz[ad].items()})
    (SONUC / "tutarlilik.json").write_text(json.dumps(analiz, ensure_ascii=False, indent=2), encoding="utf-8")

    yontem_en = {"Donut, yayınlanan CORD modeli": "Donut, published CORD model",
                 "Qwen2.5-VL 7B (sıfır eğitim)": "Qwen2.5-VL 7B (zero-shot)",
                 "Donut, kendi ince ayarım": "Donut, my own fine-tuning"}
    alanlar = sorted(TEMEL_ALANLAR)
    x = np.arange(len(alanlar))
    fig, eksen = plt.subplots(figsize=(12, 4.8))
    for i, ad in enumerate(ozet):
        eksen.bar(x + (i - 1) * 0.27, [ozet[ad]["alan_bazinda_f1"][a] for a in alanlar], 0.27,
                  label=f"{yontem_en.get(ad, ad)} (F1 {ozet[ad]['temel_alanlar']['f1']:.3f}, {ozet[ad]['sn_fis']} s)")
    eksen.set_xticks(x, [a.split(".")[1] for a in alanlar], rotation=20)
    eksen.set_ylabel("F1")
    eksen.set_ylim(0.4, 1.02)
    eksen.grid(axis="y", alpha=0.3)
    eksen.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    eksen.set_title("F1 by field (CORD test, 100 receipts)")
    plt.tight_layout()
    (SONUC / "grafikler").mkdir(exist_ok=True)
    plt.savefig(SONUC / "grafikler" / "alan_f1.png", dpi=140)
    plt.close(fig)

    e = pd.read_csv(SONUC / "donut_egitim.csv")
    fig, eksen = plt.subplots(figsize=(7, 3.8))
    eksen.plot(e["tur"], e["dogrulama_f1"], marker="o", label="Validation F1")
    eksen.axhline(ozet["Donut, yayınlanan CORD modeli"]["tum_alanlar"]["f1"], color="gray", ls="--",
                  label="Published model (test, all fields)")
    eksen.set_xlabel("Epoch")
    eksen.set_ylabel("Field F1 (all fields)")
    eksen.set_ylim(0, 1)
    eksen.grid(alpha=0.3)
    eksen.legend(fontsize=8)
    eksen.set_title("Donut fine-tuning")
    plt.tight_layout()
    plt.savefig(SONUC / "grafikler" / "egitim.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
