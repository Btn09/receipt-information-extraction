"""Donut (Kim ve ark., 2022): OCR kullanmadan görüntüden doğrudan yapılandırılmış metin üreten model.
Kodlayıcı Swin Transformer görüntüyü okuyor, çözücü JSON'u özel etiketli bir dizi olarak yazıyor:
    <s_menu><s_nm>Kopi</s_nm><s_price>25,000</s_price></s_menu> ...
"""
import re

import torch
from transformers import DonutProcessor, VisionEncoderDecoderModel

GOREV = "<s_cord-v2>"


def json2token(veri, anahtarlar=None):
    """JSON'u Donut'un öğrendiği etiketli diziye çevirir; görülen anahtarları 'anahtarlar' kümesine ekler."""
    if isinstance(veri, dict):
        parcalar = []
        for k in sorted(veri):
            if anahtarlar is not None:
                anahtarlar.update({f"<s_{k}>", f"</s_{k}>"})
            parcalar.append(f"<s_{k}>{json2token(veri[k], anahtarlar)}</s_{k}>")
        return "".join(parcalar)
    if isinstance(veri, list):
        return "<sep/>".join(json2token(v, anahtarlar) for v in veri)
    return str(veri)


class DonutCikarici:
    def __init__(self, yol, cihaz=None):
        self.cihaz = cihaz or ("cuda" if torch.cuda.is_available() else "cpu")
        self.islemci = DonutProcessor.from_pretrained(yol)
        self.model = VisionEncoderDecoderModel.from_pretrained(yol).to(self.cihaz).eval()
        self.gorev = self.islemci.tokenizer(GOREV, add_special_tokens=False, return_tensors="pt").input_ids

    @torch.no_grad()
    def cikar(self, goruntuler, en_uzun=768):
        piksel = self.islemci(goruntuler, return_tensors="pt").pixel_values.to(self.cihaz)
        baslangic = self.gorev.repeat(len(goruntuler), 1).to(self.cihaz)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.cihaz == "cuda"):
            cikti = self.model.generate(
                piksel, decoder_input_ids=baslangic, max_length=en_uzun, num_beams=1, early_stopping=True,
                pad_token_id=self.islemci.tokenizer.pad_token_id, eos_token_id=self.islemci.tokenizer.eos_token_id,
                use_cache=True, bad_words_ids=[[self.islemci.tokenizer.unk_token_id]])
        sonuc = []
        for dizi in self.islemci.batch_decode(cikti):
            dizi = dizi.replace(self.islemci.tokenizer.eos_token, "").replace(self.islemci.tokenizer.pad_token, "")
            dizi = re.sub(r"<.*?>", "", dizi, count=1).strip()  # görev etiketini at
            sonuc.append(self.islemci.token2json(dizi))
        return sonuc
