#!/usr/bin/env python3
"""Kullanim: python3 olc.py <mini_gpt> <model.bin> [rapor.txt]
gunluk_sorular.txt sorularini modele tek tek sorar, konu konu puanlar."""
import collections, os, re, subprocess, sys

def sorular(yol):
    konu = None
    for l in open(yol, encoding='utf-8'):
        l = l.strip()
        if l.startswith('# ') and ' ' not in l[2:]:
            konu = l[2:]
        elif konu and ' | ' in l:
            q, kalip = l.split(' | ', 1)
            yield konu, q, kalip

def main():
    program, model = sys.argv[1], sys.argv[2]
    S = list(sorular(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gunluk_sorular.txt')))
    cikti = subprocess.run([program, 'chat', model], input=''.join(q + '\n' for _, q, _ in S) + 'quit\n',
                           capture_output=True, text=True, check=True).stdout
    cevap = [p.split('\n')[0].strip() for p in cikti.split('AI : ')[1:]]
    if len(cevap) != len(S):
        sys.exit(f'HATA: {len(S)} soru soruldu, {len(cevap)} cevap okundu')
    puan = collections.defaultdict(lambda: [0, 0])
    satirlar = []
    for (konu, q, kalip), c in zip(S, cevap):
        ok = re.search(kalip, c) is not None
        # "bilmiyorum" cevaplari yalniz beklendigi yerde dogru sayilir
        if re.search(r'do not (understand|know that word)', c) and 'do not' not in kalip and q != 'why?' and 'mean' not in q:
            ok = False
        puan[konu][0] += ok
        puan[konu][1] += 1
        satirlar.append(f"{'OK ' if ok else 'X  '} [{konu}] {q} -> {c}")
    ozet = [f'{k}: {a}/{b}' for k, (a, b) in puan.items()]
    ozet.append(f'TOPLAM: {sum(a for a, _ in puan.values())}/{len(S)}')
    print('\n'.join(ozet))
    if len(sys.argv) > 3:
        open(sys.argv[3], 'w', encoding='utf-8').write('\n'.join(ozet + [''] + satirlar) + '\n')

if __name__ == '__main__':
    main()
