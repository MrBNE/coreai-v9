// CoreAI sohbet: modelin ham cevabi, elle yazilmis kural yok.
// chat chat <kayit>   (sozluk: COREAI_BPE ya da bpe_coreai.txt)
#include "kayit.hpp"
#include "tokenizer.hpp"
#include <cstdlib>
#include <iostream>

static std::string answer(const Model& model, const Tokenizer& tk, const std::string& q) {
    std::vector<uint32_t> ids{uint32_t(tk.userId())};
    for (uint32_t id : tk.text(q)) ids.push_back(id);
    ids.push_back(uint32_t(tk.aiId()));
    const size_t block = model.config().block, begin = ids.size();
    if (begin >= block) return "that is too long.";
    while (ids.size() < block && ids.size() - begin < 40) {
        auto logits = model.forward(ids);
        const float* row = &logits->data[(logits->rows - 1) * logits->cols];
        const uint32_t next = uint32_t(std::max_element(row, row + logits->cols) - row);
        if (next == BPE::EOS || int(next) == tk.userId() || int(next) == tk.aiId()) break;
        ids.push_back(next);
    }
    return tk.decode({ids.begin() + begin, ids.end()});
}

int main(int argc, char** argv) {
    try {
        if (argc < 3) throw std::runtime_error("kullanim: chat chat <kayit>");
        Tokenizer tk;
        const char* env = std::getenv("COREAI_BPE");
        if (!tk.load(env ? env : "bpe_coreai.txt")) throw std::runtime_error("sozluk okunamadi");
        // model ayari kaydin basligindan okunur
        ModelConfig c;
        {
            std::ifstream f(argv[2], std::ios::binary);
            f.seekg(8);
            if (!f.read(reinterpret_cast<char*>(&c), sizeof c)) throw std::runtime_error("kayit okunamadi");
        }
        if (c.vocab != size_t(tk.vocabSize())) throw std::runtime_error("sozluk ile kayit uyusmuyor");
        Model model(c, 1);
        AdamW opt(model.parameters());
        uint64_t step = 0;
        double best = 0;
        if (!loadCheckpoint(argv[2], c, step, best, opt)) throw std::runtime_error("kayit bulunamadi");
        for (auto& p : model.parameters()) p->requiresGrad = false;  // cevapta turev gerekmez
        for (std::string q; std::cout << "You: " << std::flush, std::getline(std::cin, q) && q != "quit";)
            std::cout << "AI : " << answer(model, tk, q) << "\n";
    } catch (const std::exception& e) {
        std::cerr << "HATA: " << e.what() << "\n";
        return 1;
    }
}
