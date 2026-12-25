// BPE'yi TinyStories uzerinde egitir ve dogrulama metninde olcer.
// Kullanim: bpe_egit <egitim.txt> <dogrulama.txt> <cikti.bpe> [sozluk=4096]
#include "bpe.hpp"
#include <cstdio>
#include <cstdlib>
#include <set>

// hikaye ayiraci atilir, egri cift tirnaklar duz tirnak yapilir
static std::vector<std::string> oku(const char* yol) {
    std::ifstream f(yol);
    std::vector<std::string> out;
    for (std::string l; std::getline(f, l);) {
        for (const char* q : {"\xE2\x80\x9C", "\xE2\x80\x9D"})
            for (size_t p; (p = l.find(q)) != std::string::npos;) l.replace(p, 3, "\"");
        if (!l.empty() && l != "<|endoftext|>") out.push_back(l);
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc < 4) { std::puts("Kullanim: bpe_egit egitim dogrulama cikti [sozluk]"); return 1; }
    const auto tr = oku(argv[1]), va = oku(argv[2]);
    if (tr.empty() || va.empty()) { std::puts("HATA: metin okunamadi"); return 1; }
    const int hedef = argc > 4 ? std::atoi(argv[4]) : 4096;

    BPE b;
    b.train(tr, hedef - BPE::BASE);
    if (!b.save(argv[3])) { std::puts("HATA: kayit yazilamadi"); return 1; }

    long kelime = 0, token = 0, hata = 0;
    for (const auto& l : va) {
        const auto w = BPE::words(l);
        const auto ids = b.encode(l);
        kelime += long(w.size());
        token += long(ids.size());
        hata += b.decode(ids) != BPE::join(w);
    }
    long trToken = 0;
    for (const auto& l : tr) trToken += long(b.encode(l).size());

    std::printf("sozluk %d | egitim satiri %zu | egitim tokeni %ld\n", b.size(), tr.size(), trToken);
    std::printf("dogrulama: kelime %ld | token %ld | kelime basina %.3f | geri donus hatasi %ld\n",
                kelime, token, double(token) / double(kelime), hata);
    for (const char* s : {"hello, how are you?", "what time is it?", "my shoes are twelve dollars.", "i have a toothache."}) {
        std::printf("%s ->", s);
        for (int id : b.encode(s)) {
            std::string p; bool son = false; b.expand(id, p, son);
            std::printf(" %s%s", p.c_str(), son ? "" : "-");
        }
        std::printf("\n");
    }
    return hata != 0;
}
