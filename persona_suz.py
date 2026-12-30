"""Persona-Chat'i suzer: kisa, kisisel iddia icermeyen 'user: .. ai: ..' ciftleri.
Kullanim: python3 persona_suz.py <train_none_original_no_cands.txt> <cikti.txt>"""
import collections, random, re, sys
from veri_uret import key

EN_FAZLA_KELIME = 14
# cevapta uydurma ozgecmis istemiyoruz: kimlik ve karakter bizim setten gelir
IDDIA = re.compile(r"\b(i am|i'm|im|i have|i've|ive|i had|my|mine|i work|i worked|i live|i lived|i was|i got|i just|"
                   r"i like|i love|i enjoy|i hate|i play|i drive|i own|i go|i do|i did|i used|i will|i'll|we|our)\b")
UYGUNSUZ = re.compile(r"\b(sex|sexy|drunk|beer|wine|vodka|alcohol|smoke|smoking|drugs?|kill|killed|die|died|dead|death|"
                      r"gun|guns|hell|damn|stupid|hate|god|church|divorced?|cancer)\b")

def duzelt(s):
    s = re.sub(r"\s+([?.!,])", r"\1", s.strip().lower())
    return re.sub(r"\s+", " ", s)

def neden_elenir(soru, cevap, yasak):
    for s in (soru, cevap):
        if '__silence__' in s or not s: return 'bos'
        if len(s.split()) > EN_FAZLA_KELIME: return 'uzun'
        if UYGUNSUZ.search(s): return 'uygunsuz konu'
        if not re.fullmatch(r"[a-z0-9 ?.!,'\-]+", s): return 'garip karakter'
    if IDDIA.search(cevap): return 'kisisel iddia'
    if key(soru) in yasak: return 'olcum sorusu'
    return None

def yasaklar():
    with open('gunluk_sorular.txt', encoding='utf-8') as f:
        return {key(l.split(' | ')[0]) for l in f if ' | ' in l and not l.startswith('#')}

def main(girdi, cikti):
    yasak, sayac, tutulan = yasaklar(), collections.Counter(), {}
    with open(girdi, encoding='utf-8') as f:
        for satir in f:
            parca = satir.rstrip('\n').split(' ', 1)
            if len(parca) < 2 or '\t' not in parca[1]: continue
            soru, cevap = (duzelt(x) for x in parca[1].split('\t')[:2])
            sayac['toplam cift'] += 1
            n = neden_elenir(soru, cevap, yasak)
            if n: sayac['elenen: ' + n] += 1
            elif soru in tutulan: sayac['elenen: ayni soru'] += 1  # bir soruya tek cevap
            else: tutulan[soru] = cevap
    satirlar = [f'user: {s} ai: {c}' for s, c in tutulan.items()]
    with open(cikti, 'w', encoding='utf-8') as f:
        f.write('\n'.join(satirlar) + '\n')
    for k, v in sayac.most_common(): print(f'{k}: {v}')
    print('tutulan:', len(satirlar))
    print('--- rastgele 100 ornek ---')
    for l in random.Random(1).sample(satirlar, min(100, len(satirlar))): print(l)
    if not satirlar: sys.exit('HATA: hic satir kalmadi')

if __name__ == '__main__':
    main(*sys.argv[1:3])
