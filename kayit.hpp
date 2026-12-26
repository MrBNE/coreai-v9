// Kayit dosyasi: model ayari, adim, agirliklar ve AdamW durumu.
#pragma once
#include "model.hpp"
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

inline const char MAGIC[8] = "COREAI1";

inline void saveCheckpoint(const std::string& path, const ModelConfig& c, uint64_t step, double best, const AdamW& opt) {
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary);
        f.write(MAGIC, 8);
        f.write(reinterpret_cast<const char*>(&c), sizeof c);
        f.write(reinterpret_cast<const char*>(&step), sizeof step);
        f.write(reinterpret_cast<const char*>(&best), sizeof best);
        opt.save(f);
        if (!f) throw std::runtime_error("kayit yazilamadi: " + path);
    }
    if (std::rename(tmp.c_str(), path.c_str())) throw std::runtime_error("kayit adlandirilamadi: " + path);
}

inline bool loadCheckpoint(const std::string& path, const ModelConfig& c, uint64_t& step, double& best, AdamW& opt) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char m[8];
    ModelConfig got;
    f.read(m, 8);
    f.read(reinterpret_cast<char*>(&got), sizeof got);
    f.read(reinterpret_cast<char*>(&step), sizeof step);
    f.read(reinterpret_cast<char*>(&best), sizeof best);
    if (!f || std::memcmp(m, MAGIC, 8) || std::memcmp(&got, &c, sizeof c) || !opt.load(f))
        throw std::runtime_error("kayit bozuk ya da model ayari farkli: " + path);
    return true;
}

