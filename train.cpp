// CoreAI egitimi: on egitim (hikaye) ve ince ayar (diyalog), kayittan devam eder.
// train pretrain|finetune --bpe F --data F --valid F --out F [secenekler]
#include "kayit.hpp"
#include "veri.hpp"
#include <chrono>
#include <cstring>
#include <map>

struct Args {
    std::map<std::string, std::string> kv;
    std::string str(const char* k, const char* def = nullptr) const {
        auto it = kv.find(k);
        if (it != kv.end()) return it->second;
        if (!def) throw std::runtime_error(std::string("eksik secenek --") + k);
        return def;
    }
    double num(const char* k, double def) const { return kv.count(k) ? std::stod(kv.at(k)) : def; }
};

// isinma, sonra kosinusle %10'a inis
static float learningRate(size_t step, size_t total, size_t warm, float peak) {
    if (step < warm) return peak * float(step + 1) / float(warm);
    const float t = std::min(1.0f, float(step - warm) / float(std::max<size_t>(1, total - warm)));
    return peak * (0.1f + 0.45f * (1.0f + std::cos(3.14159265f * t)));
}

static double validLoss(const Model& model, const Corpus& v, size_t block, bool dialog) {
    double total = 0;
    int n = 0;
    const size_t count = std::min<size_t>(32, v.start.size());
    for (size_t i = 0; i < count; ++i) {
        const Window w = makeWindow(v, i * (v.start.size() / count), block, dialog);
        if (w.in.empty()) continue;
        auto logits = model.forward(w.in);
        logits->requiresGrad = false;
        total += Ops::crossEntropyLoss(logits, w.out, w.w)->data[0];
        ++n;
    }
    return total / std::max(1, n);
}

static int run(const std::string& mode, const Args& a) {
    const bool dialog = mode == "finetune";
    if (!dialog && mode != "pretrain") throw std::runtime_error("mod: pretrain ya da finetune");

    Tokenizer tk;
    if (!tk.load(a.str("bpe"))) throw std::runtime_error("sozluk okunamadi");
    ModelConfig c;
    c.vocab = size_t(tk.vocabSize());
    c.block = size_t(a.num("block", 256));
    c.layers = size_t(a.num("layers", 6));
    c.heads = size_t(a.num("heads", 6));
    c.dim = size_t(a.num("dim", 192));
    c.ff = size_t(a.num("ff", 768));

    const Corpus data = readCorpus(a.str("data"), tk, dialog);
    const Corpus valid = readCorpus(a.str("valid"), tk, dialog, 200000);
    const uint32_t seed = uint32_t(a.num("seed", 42));
    Model model(c, seed);
    AdamW opt(model.parameters(), 1e-3f, 0.9f, 0.99f, 1e-8f, 0.1f);

    const std::string out = a.str("out");
    const size_t batch = size_t(a.num("batch", 8));
    const size_t total = size_t(a.num("tokens", dialog ? 5e6 : 1e7) / double(batch * c.block)) + 1;
    const size_t warm = std::max<size_t>(1, total / 20);
    const float peak = float(a.num("lr", dialog ? 2e-4 : 6e-4));
    const size_t every = size_t(a.num("every", 200));
    const double minutes = a.num("minutes", 300);

    uint64_t step = 0;
    double best = 1e30;
    if (loadCheckpoint(out, c, step, best, opt)) std::printf("kayittan devam: adim %llu\n", (unsigned long long)step);
    else if (a.kv.count("from")) {  // ince ayar: yalniz agirliklar alinir, sayaclar sifirlanir
        uint64_t s = 0;
        double b = 0;
        if (!loadCheckpoint(a.str("from"), c, s, b, opt)) throw std::runtime_error("--from bulunamadi");
        opt = AdamW(model.parameters(), 1e-3f, 0.9f, 0.99f, 1e-8f, 0.1f);
    }
    std::printf("parametre %zu | veri %zu token, %zu belge | hedef adim %zu\n",
                model.parameterCount(), data.tok.size(), data.start.size(), total);

    const auto t0 = std::chrono::steady_clock::now();
    auto seconds = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    double sum = 0;
    size_t seen = 0, since = 0;
    while (step < total) {
        // ornekler yalniz (seed, adim)'a bagli: kesilip devam eden egitim ayni sonucu verir
        std::seed_seq sq{seed, uint32_t(step)};
        std::mt19937 rng(sq);
        opt.zeroGrad();
        double loss = 0;
        for (size_t i = 0; i < batch; ++i) {
            const Window w = makeWindow(data, rng() % data.start.size(), c.block, dialog);
            if (w.in.empty()) continue;
            auto L = Ops::crossEntropyLoss(model.forward(w.in), w.out, w.w);
            loss += L->data[0] / double(batch);
            seen += w.in.size();
            L->backward();
        }
        if (!std::isfinite(loss)) throw std::runtime_error("kayip sayi degil, egitim durdu");
        opt.scaleGrad(1.0f / float(batch));
        opt.clipGradNorm(1.0f);
        opt.setLearningRate(learningRate(step, total, warm, peak));
        opt.step();
        ++step;
        sum += loss;
        ++since;
        const bool timeUp = seconds() > minutes * 60;
        if (step % every == 0 || step == total || timeUp) {
            const double v = validLoss(model, valid, c.block, dialog);
            std::printf("adim %llu/%zu | egitim %.4f | dogrulama %.4f | %.0f token/sn | %.0f sn\n",
                        (unsigned long long)step, total, sum / double(since), v, double(seen) / seconds(), seconds());
            std::fflush(stdout);
            const bool better = v < best;
            if (better) best = v;
            saveCheckpoint(out, c, step, best, opt);
            if (dialog && better) saveCheckpoint(out + ".best", c, step, best, opt);
            sum = 0;
            since = 0;
        }
        if (timeUp) break;
    }
    std::printf(step >= total ? "BITTI\n" : "SURE DOLDU, ayni komutla devam eder\n");
    return 0;
}

int main(int argc, char** argv) {
    try {
        if (argc < 2 || argc % 2) throw std::runtime_error("kullanim: train pretrain|finetune --anahtar deger ...");
        Args a;
        for (int i = 2; i + 1 < argc; i += 2) {
            if (std::strncmp(argv[i], "--", 2)) throw std::runtime_error("secenek -- ile baslamali");
            a.kv[argv[i] + 2] = argv[i + 1];
        }
        return run(argv[1], a);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "HATA: %s\n", e.what());
        return 1;
    }
}
