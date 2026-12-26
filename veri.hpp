// Veri okuma ve ornek penceresi kurma.
#pragma once
#include "tokenizer.hpp"
#include <cstdio>
#include <random>
#include <stdexcept>
#include <unordered_map>

// Belgeler (hikaye ya da diyalog) tek dizide; start[i] belgenin basladigi yer.
// weight: kayipta token agirligi (diyalogda cevap tokenleri onemli).
struct Corpus {
    std::vector<uint16_t> tok;
    std::vector<float> weight;
    std::vector<size_t> start;

    void add(const std::vector<uint32_t>& ids, int aiId) {
        if (ids.empty()) return;
        start.push_back(tok.size());
        bool answer = aiId < 0;  // hikayede her token tam agirlikli
        for (uint32_t id : ids) {
            tok.push_back(uint16_t(id));
            weight.push_back(answer ? 1.0f : 0.1f);
            if (int(id) == aiId) answer = true;
        }
    }
};

// dialog=true: her satir "user: .. ai: .."; degilse hikayeler "<|endoftext|>" ile ayrilir
inline Corpus readCorpus(const std::string& path, const Tokenizer& tk, bool dialog, size_t maxTokens = size_t(-1)) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("dosya acilamadi: " + path);
    Corpus c;
    std::unordered_map<std::string, std::vector<int>> cache;  // kelime basina bir kez BPE
    std::vector<uint32_t> doc;
    auto encode = [&](const std::string& s) {
        for (const auto& w : BPE::words(s)) {
            auto it = cache.find(w);
            if (it == cache.end()) it = cache.emplace(w, tk.bpe.encodeWord(w)).first;
            doc.insert(doc.end(), it->second.begin(), it->second.end());
        }
    };
    auto flush = [&] {
        if (!doc.empty()) doc.push_back(BPE::EOS), c.add(doc, -1), doc.clear();
    };
    for (std::string l; c.tok.size() < maxTokens && std::getline(f, l);) {
        if (dialog) c.add(tk.dialog(l), tk.aiId());
        else if (l.find("<|endoftext|>") != std::string::npos) flush();
        else encode(l);
    }
    flush();
    if (c.tok.size() < 2) throw std::runtime_error("veri bos: " + path);
    return c;
}

struct Window { std::vector<uint32_t> in, out; std::vector<float> w; };

// pencere her zaman bir belge basinda baslar; sigan sonraki belgelerle dolar
inline Window makeWindow(const Corpus& c, size_t doc, size_t block, bool wholeDocs) {
    const size_t a = c.start[doc];
    size_t end = std::min(a + block + 1, c.tok.size());
    if (wholeDocs) {  // diyalog: yarim konusma alinmaz
        size_t fit = a;
        for (size_t d = doc + 1; d <= c.start.size(); ++d) {
            const size_t e = d < c.start.size() ? c.start[d] : c.tok.size();
            if (e - a > block + 1) break;
            fit = e;
        }
        if (fit > a) end = fit;  // tek konusma bile sigmiyorsa kesilir
    }
    Window x;
    for (size_t i = a; i + 1 < end; ++i) {
        x.in.push_back(c.tok[i]);
        x.out.push_back(c.tok[i + 1]);
        x.w.push_back(c.weight[i + 1]);
    }
    return x;
}
