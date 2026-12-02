"""Tarayıcıda fiş fotoğrafı yükleyip çıkarılan bilgileri görmek için arayüz.

Çalıştırma:  python demo.py   ->  http://127.0.0.1:7860
"""
import os
from pathlib import Path

import gradio as gr
import pandas as pd

from src.cikarim import FisOkuyucu

okuyucu = FisOkuyucu(os.environ.get("YONTEM", "donut"))
ORNEKLER = sorted(str(p) for p in (Path(__file__).parent / "ornekler").glob("*.jpg"))


def oku(goruntu):
    if goruntu is None:
        return pd.DataFrame(), "Önce bir fiş fotoğrafı yükleyin."
    f = okuyucu.oku(goruntu)
    kalemler = pd.DataFrame([{"Ürün": k["ad"], "Adet": k["adet"], "Tutar": k["tutar"]} for k in f["kalemler"]])
    t = f["tutarlilik"]
    uyari = {"tutarli": "Kalemlerin toplamı fişteki toplamla tutuyor.",
             "elle_kontrol": f"**Elle kontrol önerilir:** kalemlerin toplamı {t['kalem_toplami']:,.0f}, "
                             f"fişteki tutar {t['hedef']:,.0f}.",
             "kontrol_edilemedi": "Tutarlılık kontrol edilemedi."}[t["durum"]]
    ozet = (f"| Alan | Değer |\n|---|---|\n| Ara toplam | {f['ara_toplam'] or '-'} |\n| Vergi | {f['vergi'] or '-'} |\n"
            f"| **Toplam** | **{f['toplam'] or '-'}** |\n| Nakit | {f['nakit'] or '-'} |\n"
            f"| Para üstü | {f['para_ustu'] or '-'} |\n\n{uyari}\n\n{f['sure_sn']} sn")
    return kalemler, ozet


with gr.Blocks(title="Receipt Information Extraction") as arayuz:
    gr.Markdown("## Receipt Information Extraction\nFiş fotoğrafından ürünleri ve toplamları çıkarır (OCR kullanmadan, Donut).")
    with gr.Row():
        giris = gr.Image(type="pil", label="Fiş")
        with gr.Column():
            tablo = gr.Dataframe(label="Kalemler")
            ozet = gr.Markdown()
    gr.Button("Oku", variant="primary").click(oku, giris, [tablo, ozet])
    if ORNEKLER:
        gr.Examples(ORNEKLER, giris)

if __name__ == "__main__":
    arayuz.launch()
