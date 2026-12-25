// Gradyan kontrolu: analitik turevi sonlu farkla karsilastirir.
// Derleme: g++ -O2 -std=c++17 gradkontrol.cpp -o gradkontrol
#include "transformer.hpp"
#include <cstdio>
#include <numeric>

int main() {
#if defined(__AVX2__) && defined(__FMA__)
    std::puts("AVX2: acik");
#else
    std::puts("AVX2: kapali");
#endif
    TransformerConfig c;
    c.vocabSize = 24; c.blockSize = 12; c.nLayer = 2; c.nHead = 2; c.nEmbd = 16;
    MiniGPT model(c, 7);
    std::mt19937 rng(7);
    auto params = model.parameters();
    // norm katsayilari disindaki agirliklar buyutulur: turevler olculebilir olsun
    for (auto& p : params) if (p->rows > 1) p->initNormal(0.3f, rng);
    const std::vector<uint32_t> x = {0,5,7,2,9,11,3,8,14,6}, y = {5,7,2,9,11,3,8,14,6,0};
    const std::vector<float> w = {1,1,1,1,1,3,3,3,3,3};
    auto loss = [&] { return Ops::crossEntropyLoss(model.forward(x), y, w); };
    loss()->backward();

    int bad = 0;
    for (size_t k = 0; k < params.size(); ++k) {
        auto& p = params[k];
        // turevi en buyuk 4 eleman + rastgele 4 eleman
        std::vector<size_t> idx(p->size());
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 4, idx.end(),
            [&](size_t a, size_t b) { return std::fabs(p->grad[a]) > std::fabs(p->grad[b]); });
        idx.resize(4);
        for (int i = 0; i < 4; ++i) idx.push_back(rng() % p->size());
        double worst = 0;
        for (size_t i : idx) {
            const float old = p->data[i], eps = 1e-2f;
            p->data[i] = old + eps; const double up = loss()->data[0];
            p->data[i] = old - eps; const double down = loss()->data[0];
            p->data[i] = old;
            const double num = (up - down) / (2.0 * eps), an = p->grad[i];
            const double err = std::fabs(num - an) / std::max(0.01, std::fabs(num) + std::fabs(an));
            worst = std::max(worst, err);
        }
        const bool ok = worst < 0.02;
        bad += !ok;
        std::printf("tensor %2zu (%zux%zu) en buyuk hata %.4f %s\n", k, p->rows, p->cols, worst, ok ? "OK" : "HATA");
    }
    std::printf("%s (%d/%zu hatali)\n", bad ? "BASARISIZ" : "GRADYAN DOGRU", bad, params.size());
    return bad != 0;
}
