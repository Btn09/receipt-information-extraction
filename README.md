# Receipt Information Extraction: Items and Totals from Photos

**English** | [Türkçe](README.tr.md)

A system that extracts item names, quantities, prices, subtotal, tax, total, cash paid and change from photos of grocery and
restaurant receipts as structured data (JSON). It replaces manual entry of receipts in areas such as expense management,
accounting and insurance.

I compared three approaches:

| Method | What it does |
| --- | --- |
| **Donut, my own fine-tuning** | I trained the document understanding model `donut-base` on the CORD training set for 20 epochs (45 min on an RTX 5070 Ti). No OCR: the model writes JSON directly from the image |
| Donut, published CORD model | The model trained and released by the model authors on the same data, as an upper reference |
| Qwen2.5-VL 7B, zero-shot | A general-purpose vision-language model (Ollama) is shown the receipt and asked for JSON; no training at all |

I also added a **consistency check** on the extracted data: if the sum of the items does not match the subtotal on the
receipt, the receipt is flagged for "manual review".

## Data

[CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2): 1,000 receipts from Indonesia (800 training, 100
validation, 100 test). Items and total fields are labeled on every receipt. The training epoch was selected on the
validation set; the results below are on the test set.

## Evaluation

- **Field F1:** prediction and label are flattened into (field, value) pairs and compared; item order is ignored. For
  numeric values only the digits are compared (`25,000` and `Rp 25.000` are the same); for text, whitespace and letter case
  are normalized.
- **Core fields:** the 8 fields that all three methods try to extract (item name, quantity, price, subtotal, tax, total,
  cash, change). Since the zero-shot model does not know all of CORD's field names, the comparison is done on these.
- **Total amount accuracy:** the most important field from a business point of view; measured on the 95 receipts whose
  label contains a total.

## Results (test, 100 receipts)

| Method | Core field F1 | Precision | Recall | All fields F1 | Total correct | Time/receipt |
| --- | --- | --- | --- | --- | --- | --- |
| Donut, published model | **0.899** | 0.889 | 0.910 | **0.873** | 93/95 | **0.15 s** |
| **Donut, my own fine-tuning** | 0.881 | **0.895** | 0.867 | 0.838 | 88/95 | **0.15 s** |
| Qwen2.5-VL 7B, zero-shot | 0.823 | 0.750 | **0.912** | 0.742 | **94/95** | 3.74 s |

Times are on an RTX 5070 Ti; in the Docker image, my own model takes 2.4 seconds per receipt on the CPU.

![F1 by field](degerlendirme/grafikler/alan_f1.png)

### What I learned

- **45 minutes of training came very close to the published model:** 0.881 vs 0.899 on core fields. The gap is largest on
  subtotal, tax and quantity; it read the total correctly on 88 of 95 receipts (published model: 93). Validation F1 did not
  improve after epoch 13; data augmentation (rotation, blur) would probably help more than longer training.
- **The untrained general model read the total best** (94 of 95), but its precision is low: it fills in fields that are not
  on the receipt. On receipts whose label has no change or cash amount, it added change 27 times and cash 22 times; F1 on
  the tax field is only 0.49. It is also 25 times slower.
- **Item names are the hardest field for every method** (F1 0.77-0.79): in abbreviated, half-legible Indonesian item names,
  a single wrong letter makes the field wrong.
- **The choice depends on the need:** if only the total is needed (e.g. expense approval), the untrained general model is
  enough. If item-level data is needed (e.g. inventory, accounting entries), the fine-tuned Donut is both more accurate and
  25 times faster.

![training](degerlendirme/grafikler/egitim.png)

### Does the consistency check work?

Rule: if the sum of the items differs from the subtotal (or the total, if there is no subtotal) by more than 1%, the receipt
is sent to a person. With my own model:

| | |
| --- | --- |
| Receipts flagged | 21% |
| Flagged receipts that actually have an error | 86% |
| Receipts with a misread total that were caught | 5 of 7 (71%) |
| Receipts with at least one wrong field that were caught | 36% |

Flagging is precise (few false alarms) and catches most total errors; but a typo in an item name does not break the sum, so
it cannot catch every error. The rule could not catch the zero-shot model's only wrong total (334,011 instead of 334,000).

## API and demo

The trained model weights (809 MB) are under [Releases](../../releases). Extract them to `models/donut-cord/`; if the folder
does not exist, the service downloads and uses the published CORD model.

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

(`kalemler`: items, `toplam`: total, `tutarlilik`: consistency check, here consistent.)

Qwen2.5-VL can be used with `YONTEM=vlm` (requires `qwen2.5vl:7b` in Ollama).

With Docker (with the model under `models/donut-cord/`):

```bash
docker build -t receipt-information-extraction .
docker run -p 8000:8000 receipt-information-extraction
```

## Running

```bash
pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download as s; s('naver-clova-ix/cord-v2', repo_type='dataset', local_dir='data/cord-v2')"
python -m src.egit_donut --tur 20          # ~45 minutes, best model in models/donut-cord
python -m src.degerlendir                  # three methods, test set
python -m src.analiz                       # consistency analysis and figures
pytest                                     # tests that need no model
```

## Project structure

```
src/
  veri.py          CORD loading
  donut.py         Donut extractor, JSON <-> tagged sequence conversion
  egit_donut.py    fine-tuning
  vlm.py           zero-shot with Qwen2.5-VL
  metrikler.py     field F1, total amount accuracy
  degerlendir.py   comparison
  cikarim.py       standard output, number parsing, consistency check
  analiz.py        consistency analysis, figures
api/app.py         FastAPI service
demo.py            Gradio interface
degerlendirme/     predictions of each method, summary, training log, figures
tests/             unit and API tests
```

## Limitations

- The data is Indonesian receipts; for Turkish receipts (different layout, VAT lines, cash register format) the model must
  be retrained. The training code is ready for this; what is needed is labeled Turkish receipt data.
- The photos are mostly flat and legible; performance drops on crumpled, tilted or poorly lit receipts.
- The consistency rule only looks at totals; item name errors would need matching against a dictionary or product catalog.

## References and licenses

- G. Kim et al. *OCR-free Document Understanding Transformer.* ECCV 2022 (Donut, MIT license).
- S. Park et al. *CORD: A Consolidated Receipt Dataset for Post-OCR Parsing.* NeurIPS 2019 Workshop (CC BY 4.0).
- The three receipts in `ornekler/` are from the CORD test set.

## Author

Batın Dikilitaş, Kocaeli University, Artificial Intelligence and Machine Learning
