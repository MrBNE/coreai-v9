# CoreAI v9

v8.1 donduruldu; v9 ayni birikimle temiz bir sayfa.

Hedef: 8 gunluk konuda A2'ye yakin, birkac turu hatirlayan, kendi yazdigimiz model.

## Sira (her adim olculmeden sonrakine gecilmez)
1. Olcum: gunluk soru listesi ve skor tablosu (bu klasor)
2. BPE tokenizer (C++)
3. Motoru hizlandirma
4. On egitim (duz metin)
5. Konu konu diyalog egitimi
6. Cok turlu hafiza

## Olcme
    python3 olc.py ./mini_gpt best_v9_seed44.bin rapor.txt

## Veri
On egitim metni: TinyStories (Eldan ve Li), https://huggingface.co/datasets/roneneldan/TinyStories
Lisans: CDLA-Sharing-1.0. Veri depoya konmaz, calisma sirasinda indirilir.
