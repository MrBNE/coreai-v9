// CoreAI modeli: RoPE'li, giris-cikis agirligi ortak kucuk transformer.
#pragma once
#include "engine_core.hpp"

struct ModelConfig {
    size_t vocab = 4098, block = 256, layers = 6, heads = 6, dim = 192, ff = 768;
};

namespace Vec {
inline float dot(const float* a, const float* b, size_t n) {
    size_t i = 0;
    float s = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    alignas(32) float t[8];
    _mm256_store_ps(t, acc);
    for (float x : t) s += x;
#endif
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}
inline void axpy(float k, const float* x, float* y, size_t n) {
    size_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 kv = _mm256_set1_ps(k);
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(kv, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
#endif
    for (; i < n; ++i) y[i] += k * x[i];
}
}

namespace Ops {

inline TensorPtr lookup(const TensorPtr& table, const std::vector<uint32_t>& ids) {
    const size_t T = ids.size(), C = table->cols;
    auto out = Tensor::create(T, C, table->requiresGrad);
    for (size_t t = 0; t < T; ++t) {
        assert(ids[t] < table->rows);
        std::copy_n(&table->data[ids[t] * C], C, &out->data[t * C]);
    }
    if (out->requiresGrad) {
        out->parents = { table };
        Tensor* o = out.get();
        out->backwardFn = [table, o, ids, C] {
            for (size_t t = 0; t < ids.size(); ++t)
                Vec::axpy(1.0f, &o->grad[t * C], &table->grad[ids[t] * C], C);
        };
    }
    return out;
}

inline TensorPtr transpose(const TensorPtr& x) {
    const size_t R = x->rows, C = x->cols;
    auto out = Tensor::create(C, R, x->requiresGrad);
    for (size_t r = 0; r < R; ++r)
        for (size_t c = 0; c < C; ++c) out->data[c * R + r] = x->data[r * C + c];
    if (out->requiresGrad) {
        out->parents = { x };
        Tensor* o = out.get();
        out->backwardFn = [x, o, R, C] {
            for (size_t r = 0; r < R; ++r)
                for (size_t c = 0; c < C; ++c) x->grad[r * C + c] += o->grad[c * R + r];
        };
    }
    return out;
}

// (cift, tek) ciftlerini konuma bagli aciyla dondurur; sign = -1 ters donus
inline void rope(float* x, size_t pos, size_t n, float sign) {
    for (size_t i = 0; i + 1 < n; i += 2) {
        const float a = float(pos) * std::pow(10000.0f, -float(i) / float(n));
        const float c = std::cos(a), s = sign * std::sin(a), u = x[i], v = x[i + 1];
        x[i] = u * c - v * s;
        x[i + 1] = u * s + v * c;
    }
}

inline TensorPtr attention(const TensorPtr& Q, const TensorPtr& K, const TensorPtr& V, size_t heads) {
    const size_t T = Q->rows, C = Q->cols, D = C / heads;
    auto out = Tensor::create(T, C, Q->requiresGrad || K->requiresGrad || V->requiresGrad);
    struct Cache { std::vector<float> q, k, v, p; };
    auto cache = std::make_shared<std::vector<Cache>>(heads);
    const float scale = 1.0f / std::sqrt(float(D));

    #pragma omp parallel for schedule(static)
    for (int64_t hi = 0; hi < int64_t(heads); ++hi) {
        Cache& h = (*cache)[hi];
        const size_t off = size_t(hi) * D;
        h.q.resize(T * D); h.k.resize(T * D); h.v.resize(T * D); h.p.assign(T * T, 0.0f);
        for (size_t t = 0; t < T; ++t) {
            std::copy_n(&Q->data[t * C + off], D, &h.q[t * D]);
            std::copy_n(&K->data[t * C + off], D, &h.k[t * D]);
            std::copy_n(&V->data[t * C + off], D, &h.v[t * D]);
            rope(&h.q[t * D], t, D, 1.0f);
            rope(&h.k[t * D], t, D, 1.0f);
        }
        for (size_t t = 0; t < T; ++t) {
            float* p = &h.p[t * T];
            float mx = -1e30f, sum = 0.0f;
            for (size_t s = 0; s <= t; ++s) mx = std::max(mx, p[s] = scale * Vec::dot(&h.q[t * D], &h.k[s * D], D));
            for (size_t s = 0; s <= t; ++s) sum += p[s] = std::exp(p[s] - mx);
            for (size_t s = 0; s <= t; ++s) {
                p[s] /= sum;
                Vec::axpy(p[s], &h.v[s * D], &out->data[t * C + off], D);
            }
        }
    }

    if (out->requiresGrad) {
        out->parents = { Q, K, V };
        Tensor* o = out.get();
        out->backwardFn = [Q, K, V, o, cache, T, C, D, heads, scale] {
            #pragma omp parallel for schedule(static)
            for (int64_t hi = 0; hi < int64_t(heads); ++hi) {
                const Cache& h = (*cache)[hi];
                const size_t off = size_t(hi) * D;
                std::vector<float> dq(T * D, 0.0f), dk(T * D, 0.0f), ds(T);
                for (size_t t = 0; t < T; ++t) {
                    const float* p = &h.p[t * T];
                    const float* g = &o->grad[t * C + off];
                    float mean = 0.0f;
                    for (size_t s = 0; s <= t; ++s) {
                        ds[s] = Vec::dot(g, &h.v[s * D], D);
                        mean += p[s] * ds[s];
                        Vec::axpy(p[s], g, &V->grad[s * C + off], D);
                    }
                    for (size_t s = 0; s <= t; ++s) {
                        const float d = p[s] * (ds[s] - mean) * scale;
                        Vec::axpy(d, &h.k[s * D], &dq[t * D], D);
                        Vec::axpy(d, &h.q[t * D], &dk[s * D], D);
                    }
                }
                for (size_t t = 0; t < T; ++t) {
                    rope(&dq[t * D], t, D, -1.0f);
                    rope(&dk[t * D], t, D, -1.0f);
                    Vec::axpy(1.0f, &dq[t * D], &Q->grad[t * C + off], D);
                    Vec::axpy(1.0f, &dk[t * D], &K->grad[t * C + off], D);
                }
            }
        };
    }
    return out;
}
}  // namespace Ops

class Model {
    struct Block { TensorPtr n1, q, k, v, o, n2, up, down; };
    ModelConfig cfg;
    TensorPtr emb, last;
    std::vector<Block> blocks;

public:
    Model(const ModelConfig& c, uint32_t seed) : cfg(c) {
        assert(c.dim % c.heads == 0 && (c.dim / c.heads) % 2 == 0);
        std::mt19937 rng(seed);
        auto weight = [&](size_t r, size_t cc, float std) {
            auto t = Tensor::create(r, cc, true);
            t->initNormal(std, rng);
            return t;
        };
        auto ones = [&] {
            auto t = Tensor::create(1, c.dim, true);
            std::fill(t->data.begin(), t->data.end(), 1.0f);
            return t;
        };
        const float std = 0.02f, resid = std / std::sqrt(2.0f * float(c.layers));
        emb = weight(c.vocab, c.dim, std);
        for (size_t i = 0; i < c.layers; ++i)
            blocks.push_back({ones(), weight(c.dim, c.dim, std), weight(c.dim, c.dim, std), weight(c.dim, c.dim, std),
                              weight(c.dim, c.dim, resid), ones(), weight(c.dim, c.ff, std), weight(c.ff, c.dim, resid)});
        last = ones();
    }

    // her konum icin sonraki token puanlari (T x vocab)
    TensorPtr forward(const std::vector<uint32_t>& ids) const {
        assert(!ids.empty() && ids.size() <= cfg.block);
        auto x = Ops::lookup(emb, ids);
        for (const auto& b : blocks) {
            auto a = Ops::rmsNorm(x, b.n1);
            a = Ops::attention(Ops::matmul(a, b.q), Ops::matmul(a, b.k), Ops::matmul(a, b.v), cfg.heads);
            x = Ops::add(x, Ops::matmul(a, b.o));
            auto f = Ops::gelu(Ops::matmul(Ops::rmsNorm(x, b.n2), b.up));
            x = Ops::add(x, Ops::matmul(f, b.down));
        }
        return Ops::matmul(Ops::rmsNorm(x, last), Ops::transpose(emb));
    }

    std::vector<TensorPtr> parameters() const {
        std::vector<TensorPtr> p{emb, last};
        for (const auto& b : blocks) p.insert(p.end(), {b.n1, b.q, b.k, b.v, b.o, b.n2, b.up, b.down});
        return p;
    }
    size_t parameterCount() const {
        size_t n = 0;
        for (const auto& p : parameters()) n += p->size();
        return n;
    }
    const ModelConfig& config() const { return cfg; }
};
