// Kullanim: bpe_test [egitim.txt]
#include "bpe.hpp"
#include <cstdio>
#include <iostream>
#include <set>

int main(int argc, char** argv) {
    std::ifstream f(argc > 1 ? argv[1] : "egitim.txt");
    std::vector<std::string> lines;
    std::set<std::string> uniq;
    for (std::string l; std::getline(f, l);)
        if (!l.empty() && l[0] != '#') {
            lines.push_back(l);
            for (auto& w : BPE::words(l)) uniq.insert(w);
        }
    if (lines.empty()) { std::cerr << "HATA: egitim dosyasi okunamadi\n"; return 1; }
    std::cout << "satir " << lines.size() << " | farkli kelime/isaret " << uniq.size() << '\n';
    int fail = 0;
    for (int m : {200, 400, 700, 5000}) {
        BPE b;
        b.train(lines, m);
        long bad = 0, tokens = 0, whole = 0, nwords = 0;
        for (const auto& l : lines) {
            auto ids = b.encode(l);
            tokens += long(ids.size());
            nwords += long(BPE::words(l).size());
            bad += b.decode(ids) != BPE::join(BPE::words(l));
        }
        for (const auto& w : uniq) whole += b.encodeWord(w).size() == 1;
        std::cout << "istenen " << m << " birlesme " << b.merges.size() << " | sozluk " << b.size()
                  << " | tek parca kelime " << whole << "/" << uniq.size()
                  << " | kelime basina token " << double(tokens) / double(nwords) << " | geri donus hatasi " << bad << '\n';
        fail += bad != 0;
    }
    BPE b, c;
    b.train(lines, 400);
    fail += !(b.save("bpe.tmp") && c.load("bpe.tmp") && c.merges == b.merges);
    std::remove("bpe.tmp");
    for (const std::string s : {"broccoli", "toothache", "astronaut", "walking", "İstanbul'da", "çiçek"}) {
        const auto ids = b.encodeWord(BPE::words(s)[0]);
        std::cout << s << " -> " << ids.size() << " parca:";
        // cok baytli harf iki parcaya bolunebilir; yalniz ASCII parcalar yazdirilir
        for (int id : ids) {
            std::string p; bool e = false; b.expand(id, p, e);
            bool ascii = true;
            for (unsigned char ch : p) ascii = ascii && ch < 128;
            std::cout << ' ' << (ascii ? p : std::string("?"));
        }
        std::cout << '\n';
        fail += b.decode(b.encode(s)) != BPE::join(BPE::words(s));
    }
    std::cout << (fail ? "BASARISIZ\n" : "TUM KONTROLLER GECTI\n");
    return fail ? 1 : 0;
}
