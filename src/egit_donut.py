"""donut-base'i CORD üzerinde ince ayarla eğitir.

Çalıştırma:  python -m src.egit_donut --tur 20
Her tur sonunda doğrulama setinde alan F1 ölçülüyor, en iyi model models/donut-cord altına kaydediliyor.
"""
import argparse
import csv
import time

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import DonutProcessor, VisionEncoderDecoderModel

from .donut import GOREV, DonutCikarici, json2token
from .metrikler import alan_f1
from .veri import KOK, oku

TABAN = "naver-clova-ix/donut-base"
CIKTI = KOK / "models" / "donut-cord"
GORUNTU = {"height": 1280, "width": 960}
EN_UZUN = 768


class FisVerisi(Dataset):
    def __init__(self, ornekler, islemci):
        self.ornekler = ornekler
        self.islemci = islemci

    def __len__(self):
        return len(self.ornekler)

    def __getitem__(self, i):
        goruntu, etiket = self.ornekler[i]
        piksel = self.islemci(goruntu, return_tensors="pt").pixel_values[0]
        hedef = json2token(etiket) + self.islemci.tokenizer.eos_token
        etiketler = self.islemci.tokenizer(hedef, add_special_tokens=False, max_length=EN_UZUN, truncation=True,
                                           padding="max_length", return_tensors="pt").input_ids[0]
        etiketler[etiketler == self.islemci.tokenizer.pad_token_id] = -100
        return piksel, etiketler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tur", type=int, default=20)
    ap.add_argument("--grup", type=int, default=2)
    ap.add_argument("--biriktir", type=int, default=4, help="gradyan biriktirme adımı")
    ap.add_argument("--ogrenme", type=float, default=3e-5)
    ap.add_argument("--sinir", type=int, default=0, help="hız denemesi için eğitim örneği sınırı")
    args = ap.parse_args()
    torch.manual_seed(0)

    egitim, dogrulama = oku("train"), oku("validation")
    if args.sinir:
        egitim = egitim[: args.sinir]

    islemci = DonutProcessor.from_pretrained(TABAN)
    islemci.image_processor.size = GORUNTU
    islemci.image_processor.do_align_long_axis = False
    anahtarlar = set()
    for _, e in egitim + dogrulama:
        json2token(e, anahtarlar)
    islemci.tokenizer.add_special_tokens({"additional_special_tokens": sorted(anahtarlar) + ["<sep/>", GOREV]})

    model = VisionEncoderDecoderModel.from_pretrained(TABAN)
    model.config.encoder.image_size = [GORUNTU["height"], GORUNTU["width"]]
    model.config.decoder.max_length = EN_UZUN
    model.decoder.resize_token_embeddings(len(islemci.tokenizer))
    model.config.pad_token_id = islemci.tokenizer.pad_token_id
    model.config.decoder_start_token_id = islemci.tokenizer.convert_tokens_to_ids(GOREV)
    # 1280x960 görüntülerde bellek 16 GB'a çok yaklaşıyordu; ara aktivasyonlar saklanmayıp yeniden hesaplanıyor
    model.gradient_checkpointing_enable()
    model.cuda().train()

    yukleyici = DataLoader(FisVerisi(egitim, islemci), batch_size=args.grup, shuffle=True, num_workers=4,
                           pin_memory=True, persistent_workers=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.ogrenme, weight_decay=0.01)
    toplam_adim = args.tur * len(yukleyici) // args.biriktir
    zamanlayici = torch.optim.lr_scheduler.OneCycleLR(opt, args.ogrenme, total_steps=toplam_adim + 1,
                                                      pct_start=0.05, anneal_strategy="cos")
    CIKTI.mkdir(parents=True, exist_ok=True)
    kayit = open(KOK / "degerlendirme" / "donut_egitim.csv", "w", newline="")
    yazici = csv.writer(kayit)
    yazici.writerow(["tur", "kayip", "dogrulama_f1", "dakika"])

    en_iyi, bas = -1.0, time.time()
    for tur in range(1, args.tur + 1):
        toplam = 0.0
        for i, (piksel, etiket) in enumerate(yukleyici, 1):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                kayip = model(pixel_values=piksel.cuda(non_blocking=True), labels=etiket.cuda(non_blocking=True)).loss
            (kayip / args.biriktir).backward()
            toplam += kayip.item()
            if i % args.biriktir == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                zamanlayici.step()

        # Doğrulama: modeli geçici olarak kaydetmeden, doğrudan aynı nesneyle tahmin
        model.eval()
        cikarici = DonutCikarici.__new__(DonutCikarici)
        cikarici.cihaz, cikarici.islemci, cikarici.model = "cuda", islemci, model
        cikarici.gorev = islemci.tokenizer(GOREV, add_special_tokens=False, return_tensors="pt").input_ids
        tahmin = []
        for j in range(0, len(dogrulama), 4):
            tahmin += cikarici.cikar([g for g, _ in dogrulama[j:j + 4]])
        f1 = alan_f1(tahmin, [e for _, e in dogrulama])["f1"]
        model.train()
        torch.cuda.empty_cache()

        dk = (time.time() - bas) / 60
        yazici.writerow([tur, round(toplam / len(yukleyici), 4), round(f1, 4), round(dk, 1)])
        kayit.flush()
        print(f"tur {tur:2d} | kayıp {toplam / len(yukleyici):.3f} | doğrulama F1 {f1:.3f} | {dk:.0f} dk", flush=True)
        if f1 > en_iyi:
            en_iyi = f1
            model.save_pretrained(CIKTI, safe_serialization=True)
            islemci.save_pretrained(CIKTI)
    kayit.close()
    print(f"En iyi doğrulama F1: {en_iyi:.3f}")


if __name__ == "__main__":
    main()
