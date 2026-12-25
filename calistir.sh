#!/usr/bin/env bash
# Kullanim: bash calistir.sh <seed>   (ADIM ortam degiskeni egitim adimini degistirir)
set -euo pipefail
S=$1
ADIM=${ADIM:-12000}

python3 veri_uret.py
g++ -O3 -mavx2 -mfma -std=c++17 -fopenmp main_gpt.cpp -o mini_gpt
g++ -O3 -mavx2 -mfma -std=c++17 -fopenmp degerlendir.cpp -o degerlendir
g++ -O2 -mavx2 -mfma -std=c++17 gradkontrol.cpp -o gradkontrol
./gradkontrol > sonuc_gradyan.txt
g++ -O2 -std=c++17 bpe_test.cpp -o bpe_test
./bpe_test egitim.txt > sonuc_bpe.txt

# kor testler: egitimle ya da acik testlerle ayni satirlar kimse gormeden ayiklanir
python3 - <<'PY'
import os, veri_uret as v
seen = set()
for f in ('egitim.txt', 'altin_test_v2.txt', 'dev_secim_v3.txt', 'dev_secim_v4.txt', 'dev_secim.txt', 'debug_set.txt'):
    seen |= {v.key(v.qa(l)[0]) for l in v.rd(f)}
for n in ('v3', 'v4'):
    yol = f'altin_test_{n}.txt'
    if not os.path.exists(yol):
        print(n, 'testi yok, atlaniyor')
        continue
    kalan, atilan = [], 0
    for l in open(yol, encoding='utf-8-sig').read().splitlines():
        if l.startswith('user:') and ' ai:' in l and v.key(v.qa(l)[0]) in seen:
            atilan += 1
        else:
            kalan.append(l)
    open(f'temiz_{n}.txt', 'w', encoding='utf-8').write('\n'.join(kalan) + '\n')
    print(n, 'ayiklanan', atilan)
PY

./mini_gpt train "$ADIM" 1 "$S" 20 | tee sonuc_egitim_seed$S.txt
M=best_v9_seed$S.bin
python3 olc.py ./mini_gpt $M sonuc_gunluk_seed$S.txt
./degerlendir altin_test_v2.txt -v --chat --model=$M > sonuc_v2_seed$S.txt
for n in v3 v4; do
  if [ -f temiz_$n.txt ]; then ./degerlendir temiz_$n.txt --chat --model=$M > sonuc_${n}_seed$S.txt 2>/dev/null; fi
done
