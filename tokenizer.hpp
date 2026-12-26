// Ortak tokenizer: egitim, sohbet ve olcum yalniz bunu kullanir.
#pragma once
#include "bpe.hpp"

struct Tokenizer {
    BPE bpe;

    bool load(const std::string& path) { return bpe.load(path); }
    // konusma sirasi isaretleri BPE sozlugunun hemen ardinda durur
    int userId() const { return bpe.size(); }
    int aiId() const { return bpe.size() + 1; }
    int vocabSize() const { return bpe.size() + 2; }

    std::vector<uint32_t> text(const std::string& s) const {
        std::vector<uint32_t> out;
        for (int id : bpe.encode(s)) out.push_back(uint32_t(id));
        return out;
    }
    // hikaye: metin + son
    std::vector<uint32_t> story(const std::string& s) const {
        auto out = text(s);
        out.push_back(BPE::EOS);
        return out;
    }
    // "user: soru ai: cevap" satiri -> [USER] soru [AI] cevap [EOS]; bicim bozuksa bos
    std::vector<uint32_t> dialog(const std::string& line) const {
        const size_t a = line.find(" ai:");
        if (line.rfind("user:", 0) != 0 || a == std::string::npos) return {};
        std::vector<uint32_t> out{uint32_t(userId())};
        for (uint32_t id : text(line.substr(5, a - 5))) out.push_back(id);
        out.push_back(uint32_t(aiId()));
        for (uint32_t id : text(line.substr(a + 4))) out.push_back(id);
        out.push_back(BPE::EOS);
        return out;
    }
    std::string decode(const std::vector<uint32_t>& ids) const {
        std::vector<int> v;
        for (uint32_t id : ids)
            if (id != BPE::EOS && int(id) < bpe.size()) v.push_back(int(id));
        return bpe.decode(v);
    }
};
