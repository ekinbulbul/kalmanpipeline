# auto_merge/

Senaryo B — Otomatik defect gruplama.

Fark: defect_id kolonuna gerek yok.
Tüm fragment'leri ver, algoritma kendi başına hangilerinin
aynı defect'e ait olduğuna geometriden karar verir.

## Scriptler

| Script | Ne yapar |
|--------|----------|
| `auto_grouper.py` | Fragment'leri otomatik gruplar (defect_id yok) |
| `auto_pipeline.py` | Uçtan uca: crop klasörü + koordinatlar.txt → sonuç |

## Kullanım

```bash
# Sadece gruplama ve birleştirme
python auto_pipeline.py \
  --folder crops/ \
  --coords koordinatlar.txt \
  --output result/ \
  --original image.png

# Parametreler
--ep-thresh   Uç nokta mesafesi eşiği px (varsayılan: 200)
--score-thresh Graf birleştirme eşiği 0-1 (varsayılan: 0.60)
```

## koordinatlar.txt formatı (5 kolon, defect_id YOK)

```
# dosya_adi             x      y      w      h
crop_1.png              245    25     153    213
crop_2.png              380    22     232    167
crop_3.png              379    169    398    271
```
