# Fiş Bilgi Çıkarma: Fotoğraftan Ürünler ve Toplamlar

[English](README.md) | **Türkçe**

Market ve restoran fişlerinin fotoğrafından ürün adlarını, adetleri, fiyatları, ara toplamı, vergiyi, toplamı, ödenen
nakdi ve para üstünü yapılandırılmış veri (JSON) olarak çıkaran bir sistem. Masraf yönetimi, muhasebe ve sigorta gibi
alanlarda fişlerin elle girilmesi yerine.

Üç yaklaşımı karşılaştırdım:

| Yöntem | Ne yapıyor |
| --- | --- |
| **Donut, kendi ince ayarım** | Belge anlama modeli `donut-base`'i CORD eğitim setiyle 20 tur eğittim (RTX 5070 Ti'de 45 dk). OCR yok: model görüntüden doğrudan JSON yazıyor |
| Donut, yayınlanan CORD modeli | Model sahiplerinin aynı veriyle eğitip yayınladığı model, karşılaştırma için üst referans |
| Qwen2.5-VL 7B, sıfır eğitim | Genel amaçlı görsel dil modeline (Ollama) fiş gösterilip JSON isteniyor; hiç eğitim yok |

Ayrıca çıkarılan veriye bir **tutarlılık kontrolü** ekledim: kalemlerin toplamı fişteki ara toplamla tutmuyorsa fiş
"elle kontrol" olarak işaretleniyor.

## Veri

[CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2): Endonezya'dan 1.000 fiş (800 eğitim, 100 doğrulama,
100 test). Her fişte ürünler ve toplam alanları etiketli. Eğitim turlarının seçimi doğrulama setinde, aşağıdaki sonuçlar
test setinde.

## Ölçüm

- **Alan F1:** Tahmin ve etiket (alan, değer) çiftlerine açılıp karşılaştırılıyor; ürünlerin sırası önemsenmiyor. Sayısal
  değerlerde yalnızca rakamlar karşılaştırılıyor (`25,000` ile `Rp 25.000` aynı), metinlerde boşluk ve harf büyüklüğü
  normalleştiriliyor.
- **Temel alanlar:** Üç yöntemin de çıkarmaya çalıştığı 8 alan (ürün adı, adet, fiyat, ara toplam, vergi, toplam, nakit,
  para üstü). Sıfır eğitimli model CORD'un bütün alan adlarını bilmediği için karşılaştırma bunlar üzerinden.
- **Toplam tutar doğruluğu:** İş açısından en önemli alan; etiketinde toplam olan 95 fişte.

## Sonuçlar (test, 100 fiş)

| Yöntem | Temel alan F1 | Kesinlik | Duyarlılık | Tüm alanlar F1 | Toplam tutar doğru | Süre/fiş |
| --- | --- | --- | --- | --- | --- | --- |
| Donut, yayınlanan model | **0,899** | 0,889 | 0,910 | **0,873** | 93/95 | **0,15 sn** |
| **Donut, kendi ince ayarım** | 0,881 | **0,895** | 0,867 | 0,838 | 88/95 | **0,15 sn** |
| Qwen2.5-VL 7B, sıfır eğitim | 0,823 | 0,750 | **0,912** | 0,742 | **94/95** | 3,74 sn |

Süreler RTX 5070 Ti'de; Docker imajında işlemciyle kendi modelim fiş başına 2,4 saniye.

![alan bazında F1](degerlendirme/grafikler/alan_f1.png)

### Ne öğrendim

- **45 dakikalık eğitim, yayınlanan modele çok yaklaştı:** temel alanlarda 0,881'e karşı 0,899. Fark en çok ara toplam,
  vergi ve adette; toplam tutarı 95 fişin 88'inde doğru okudu (yayınlanan model 93). Doğrulama F1'i 13. turdan sonra
  artmadı; daha uzun eğitimden çok veri artırma (döndürme, bulanıklaştırma) fayda sağlayabilir.
- **Hiç eğitilmemiş genel model toplamı en iyi okuyan oldu** (95'te 94), ama kesinliği düşük: fişte olmayan alanları
  dolduruyor. Etiketinde para üstü ya da nakit olmayan fişlere 27 kez para üstü, 22 kez nakit tutarı ekledi; vergi
  alanında F1 yalnızca 0,49. Bir de 25 kat yavaş.
- **Ürün adları her yöntemde en zor alan** (F1 0,77-0,79): kısaltılmış, yarı okunur Endonezce ürün adlarında tek bir
  harf hatası alanı yanlış yapıyor.
- **Seçim ihtiyaca göre:** Sadece toplam tutar lazımsa (ör. masraf onayı) eğitimsiz genel model yeterli. Kalem bazında
  veri lazımsa (ör. stok, muhasebe kaydı) ince ayarlı Donut hem daha doğru hem 25 kat hızlı.

![eğitim](degerlendirme/grafikler/egitim.png)

### Tutarlılık kontrolü işe yarıyor mu?

Kural: kalemlerin toplamı ara toplamdan (yoksa toplamdan) %1'den fazla farklıysa fiş insana gönderiliyor.
Kendi modelimde:

| | |
| --- | --- |
| İşaretlenen fiş | %21 |
| İşaretlenenlerden gerçekten hatalı olan | %86 |
| Toplamı yanlış okunan fişlerden yakalanan | 7'de 5 (%71) |
| En az bir alanı hatalı fişlerden yakalanan | %36 |

İşaretleme isabetli (boşa alarm az) ve toplam hatalarının çoğunu yakalıyor; ama bir ürün adındaki harf hatası toplamı
bozmadığı için her hatayı yakalayamıyor. Sıfır eğitimli modelin tek yanlış toplamını (334.000 yerine 334.011) kural
yakalayamadı.

## API ve demo

Eğitilmiş model ağırlıkları (809 MB) [Releases](../../releases) altında. `models/donut-cord/` klasörüne açın; klasör
yoksa servis yayınlanan CORD modelini indirip kullanıyor.

```bash
uvicorn api.app:app      # http://127.0.0.1:8000/docs
python demo.py           # http://127.0.0.1:7860
```

```bash
curl -F "dosya=@ornekler/fis_1.jpg" http://127.0.0.1:8000/fis
```
```json
{"yontem": "donut",
 "kalemler": [{"ad": "DONAT GULA", "adet": "1X", "tutar": "11,000", "tutar_sayi": 11000.0}],
 "toplam": "11,000", "tutarlilik": {"durum": "tutarli", "kalem_toplami": 11000.0, "hedef": 11000.0}, "...": "..."}
```

`YONTEM=vlm` ile Qwen2.5-VL kullanılabilir (Ollama'da `qwen2.5vl:7b` gerekli).

Docker ile (model `models/donut-cord/` altındayken):

```bash
docker build -t receipt-information-extraction .
docker run -p 8000:8000 receipt-information-extraction
```

## Çalıştırma

```bash
pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download as s; s('naver-clova-ix/cord-v2', repo_type='dataset', local_dir='data/cord-v2')"
python -m src.egit_donut --tur 20          # ~45 dakika, en iyi model models/donut-cord
python -m src.degerlendir                  # üç yöntem, test seti
python -m src.analiz                       # tutarlılık analizi ve grafikler
pytest                                     # model gerektirmeyen testler
```

## Klasör yapısı

```
src/
  veri.py          CORD okuma
  donut.py         Donut çıkarıcı, JSON <-> etiketli dizi dönüşümü
  egit_donut.py    ince ayar
  vlm.py           Qwen2.5-VL ile sıfır eğitim
  metrikler.py     alan F1, toplam tutar doğruluğu
  degerlendir.py   karşılaştırma
  cikarim.py       standart çıktı, sayı okuma, tutarlılık kontrolü
  analiz.py        tutarlılık analizi, grafikler
api/app.py         FastAPI servisi
demo.py            Gradio arayüzü
degerlendirme/     her yöntemin tahminleri, özet, eğitim kaydı, grafikler
tests/             birim ve API testleri
```

## Sınırlamalar

- Veri Endonezya fişleri; Türkçe fişlerde (farklı düzen, KDV satırları, ÖKC formatı) model yeniden eğitilmeli.
  Eğitim kodu bunun için hazır, gereken etiketli Türkçe fiş verisi.
- Fotoğraflar çoğunlukla düz ve okunaklı; buruşuk, eğik ya da ışığı kötü fişlerde başarı düşer.
- Tutarlılık kuralı yalnızca toplamlara bakıyor; ürün adı hataları için bir sözlük ya da ürün kataloğu eşleştirmesi gerekir.

## Kaynaklar ve lisanslar

- G. Kim ve ark. *OCR-free Document Understanding Transformer.* ECCV 2022 (Donut, MIT lisansı).
- S. Park ve ark. *CORD: A Consolidated Receipt Dataset for Post-OCR Parsing.* NeurIPS 2019 Workshop (CC BY 4.0).
- `ornekler/` klasöründeki üç fiş CORD test setinden alındı.

## Yazar

Batın Dikilitaş, Kocaeli Üniversitesi Yapay Zeka ve Makine Öğrenmesi
