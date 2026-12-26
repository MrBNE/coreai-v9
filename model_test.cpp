// Model ve tokenizer testleri. Derleme: g++ -O3 -mavx2 -mfma -std=c++17 -fopenmp model_test.cpp -o model_test
#include "model.hpp"
#include "tokenizer.hpp"
#include <chrono>
#include <cstdio>
#include <numeric>

static int fails = 0;
static void check(bool ok, const char* name) { std::printf("%s %s\n", ok ? "OK  " : "HATA", name); fails += !ok; }

int main() {
    ModelConfig full;
    check(Model(full, 1).parameterCount() == 3443520, "parametre sayisi 3443520");

    ModelConfig c{20, 12, 2, 2, 16, 32};
    Model m(c, 7);
    std::mt19937 rng(7);
    for (auto& p : m.parameters()) if (p->rows > 1) p->initNormal(0.3f, rng);
    const std::vector<uint32_t> x{1,5,7,2,9,11,3,8,14,6}, y{5,7,2,9,11,3,8,14,6,0};
    auto loss = [&] { return Ops::crossEntropyLoss(m.forward(x), y); };
    loss()->backward();
    double worst = 0;
    for (auto& p : m.parameters()) {
        std::vector<size_t> idx(p->size());
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 4, idx.end(),
            [&](size_t a, size_t b) { return std::fabs(p->grad[a]) > std::fabs(p->grad[b]); });
        idx.resize(4);
        for (int i = 0; i < 4; ++i) idx.push_back(rng() % p->size());
        for (size_t i : idx) {
            const float old = p->data[i], e = 1e-2f;
            p->data[i] = old + e; const double up = loss()->data[0];
            p->data[i] = old - e; const double dn = loss()->data[0];
            p->data[i] = old;
            const double num = (up - dn) / (2.0 * e), an = p->grad[i];
            worst = std::max(worst, std::fabs(num - an) / std::max(0.01, std::fabs(num) + std::fabs(an)));
        }
    }
    std::printf("     en buyuk gradyan hatasi %.4f\n", worst);
    check(worst < 0.02, "gradyan");

    auto a = m.forward(x);
    auto x2 = x; x2.back() = 4;
    auto b = m.forward(x2);
    check(std::equal(a->data.begin(), a->data.begin() + 9 * 20, b->data.begin()), "gelecek token gorulmuyor");

    BPE bpe;
    bpe.train({"hello how are you", "i am fine thank you", "\"yes\" said the cat"}, 60);
    bpe.save("test.bpe");
    Tokenizer tk;
    check(tk.load("test.bpe") && tk.decode(tk.text("hello how are you?")) == "hello how are you?", "tokenizer geri donus");
    check(tk.text("\xE2\x80\x9Cyes\xE2\x80\x9D") == tk.text("\"yes\""), "egri tirnak");
    check(tk.dialog("user: how are you? ai: i am fine.").size() > 4 && tk.dialog("bozuk satir").empty(), "diyalog bicimi");

    // kucuk model birkac satiri ezberleyebilmeli
    const std::vector<std::string> data{"user: hello ai: hello how are you", "user: how are you ai: i am fine thank you",
                                        "user: thank you ai: you are welcome", "user: bye ai: see you"};
    ModelConfig s{size_t(tk.vocabSize()), 32, 2, 4, 64, 128};
    Model small(s, 3);
    AdamW opt(small.parameters(), 3e-3f);
    double first = 0, end = 0;
    for (int step = 0; step < 150; ++step) {
        opt.zeroGrad();
        double total = 0;
        for (const auto& l : data) {
            auto ids = tk.dialog(l);
            if (ids.size() > 33) ids.resize(33);
            std::vector<uint32_t> in(ids.begin(), ids.end() - 1), out(ids.begin() + 1, ids.end());
            std::vector<float> w(out.size(), 1.0f);
            w[0] = 0.0f;  // [USER] sonrasi ilk kelime bilinemez (dort farkli soru)
            auto L = Ops::crossEntropyLoss(small.forward(in), out, w);
            total += L->data[0] / data.size();
            L->backward();
        }
        opt.scaleGrad(1.0f / data.size());
        opt.clipGradNorm(1.0f);
        opt.step();
        if (!step) first = total;
        end = total;
    }
    std::printf("     overfit kaybi %.3f -> %.4f\n", first, end);
    check(end < 0.05, "overfit");

    Model big(full, 1);
    std::vector<uint32_t> in(256), out(256);
    for (int i = 0; i < 256; ++i) in[i] = 1 + rng() % 4000, out[i] = 1 + rng() % 4000;
    Ops::crossEntropyLoss(big.forward(in), out)->backward();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 3; ++i) Ops::crossEntropyLoss(big.forward(in), out)->backward();
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 3;
    std::printf("     hiz: %.0f token/sn (256 token %.3f sn)\n", 256 / sec, sec);
    std::printf("%s (%d hata)\n", fails ? "BASARISIZ" : "TUM TESTLER GECTI", fails);
    return fails != 0;
}
