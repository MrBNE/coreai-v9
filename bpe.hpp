// CoreAI v9 alt-kelime (BPE) tokenizer'i. Bagimliligi yok.
// Kimlikler: 0 = EOS, 1..256 = kelime ici bayt, 257..512 = kelime sonu bayt, 513.. = birlesmeler.
#pragma once
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct BPE {
    static constexpr int EOS = 0, BASE = 513;
    std::vector<std::pair<int, int>> merges;           // merges[i] -> kimlik BASE+i
    std::unordered_map<uint64_t, int> rank;

    static uint64_t pairKey(int a, int b) { return (uint64_t(a) << 32) | uint32_t(b); }
    int size() const { return BASE + int(merges.size()); }

    // kucuk harf, kelime / noktalama ayrimi (kesme isareti kelimede kalir)
    static std::vector<std::string> words(std::string s) {
        for (auto& r : {std::pair<const char*, const char*>{"\xC4\xB0", "i"}, {"\xE2\x80\x99", "'"}, {"\xE2\x80\x98", "'"}, {"\xE2\x80\x9C", "\""}, {"\xE2\x80\x9D", "\""}}) {
            const std::string from = r.first;
            for (size_t p; (p = s.find(from)) != std::string::npos;) s.replace(p, from.size(), r.second);
        }
        std::vector<std::string> out;
        std::string w;
        auto flush = [&] { if (!w.empty()) out.push_back(w), w.clear(); };
        for (unsigned char c : s) {
            if (c >= 128 || (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || c == '\'') w += char(c);
            else if (c >= 'A' && c <= 'Z') w += char(c - 'A' + 'a');
            else {
                flush();
                if (c > 32 && c < 127) out.push_back(std::string(1, char(c)));
            }
        }
        flush();
        return out;
    }

    static std::vector<int> bytes(const std::string& w) {
        std::vector<int> ids;
        for (size_t i = 0; i < w.size(); ++i) ids.push_back((i + 1 == w.size() ? 257 : 1) + (unsigned char)w[i]);
        return ids;
    }

    static void apply(std::vector<int>& ids, int a, int b, int id) {
        size_t n = 0;
        for (size_t i = 0; i < ids.size(); ++n) {
            if (i + 1 < ids.size() && ids[i] == a && ids[i + 1] == b) { ids[n] = id; i += 2; }
            else ids[n] = ids[i++];
        }
        ids.resize(n);
    }

    // metinden en sik yan yana gelen ciftleri birlestirerek ogrenir (esitlikte kucuk kimlik: tekrarlanabilir)
    void train(const std::vector<std::string>& lines, int maxMerges, int minCount = 2) {
        std::map<std::string, long> freq;
        for (const auto& l : lines) for (const auto& w : words(l)) ++freq[w];
        std::vector<std::pair<std::vector<int>, long>> vocab;
        for (const auto& kv : freq) vocab.push_back({bytes(kv.first), kv.second});
        merges.clear(); rank.clear();
        while (int(merges.size()) < maxMerges) {
            std::map<std::pair<int, int>, long> count;
            for (const auto& v : vocab)
                for (size_t i = 0; i + 1 < v.first.size(); ++i) count[{v.first[i], v.first[i + 1]}] += v.second;
            std::pair<int, int> best{-1, -1};
            long bestN = 0;
            for (const auto& c : count) if (c.second > bestN) best = c.first, bestN = c.second;
            if (bestN < minCount) break;
            const int id = size();
            rank[pairKey(best.first, best.second)] = id;
            merges.push_back(best);
            for (auto& v : vocab) apply(v.first, best.first, best.second, id);
        }
    }

    std::vector<int> encodeWord(const std::string& w) const {
        std::vector<int> ids = bytes(w);
        while (ids.size() > 1) {
            int best = -1;
            size_t at = 0;
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                auto it = rank.find(pairKey(ids[i], ids[i + 1]));
                if (it != rank.end() && (best < 0 || it->second < best)) best = it->second, at = i;
            }
            if (best < 0) break;
            apply(ids, ids[at], ids[at + 1], best);
        }
        return ids;
    }

    std::vector<int> encode(const std::string& text) const {
        std::vector<int> ids;
        for (const auto& w : words(text)) for (int t : encodeWord(w)) ids.push_back(t);
        return ids;
    }

    // bir kimligin baytlari; wordEnd: kelime burada bitiyor mu
    void expand(int id, std::string& out, bool& wordEnd) const {
        if (id >= BASE) { expand(merges[id - BASE].first, out, wordEnd); expand(merges[id - BASE].second, out, wordEnd); }
        else if (id > 256) { out += char(id - 257); wordEnd = true; }
        else if (id > 0) out += char(id - 1);
    }

    static std::string join(const std::vector<std::string>& ws) {
        std::string s;
        for (const auto& w : ws) {
            const bool punct = w.size() == 1 && std::string(".,!?:;").find(w[0]) != std::string::npos;
            if (!s.empty() && !punct) s += ' ';
            s += w;
        }
        return s;
    }

    std::string decode(const std::vector<int>& ids) const {
        std::vector<std::string> ws;
        std::string cur;
        for (int id : ids) {
            bool end = false;
            expand(id, cur, end);
            if (end) ws.push_back(cur), cur.clear();
        }
        if (!cur.empty()) ws.push_back(cur);
        return join(ws);
    }

    bool save(const std::string& path) const {
        std::ofstream f(path);
        f << "coreai-bpe 1\n" << merges.size() << '\n';
        for (const auto& m : merges) f << m.first << ' ' << m.second << '\n';
        return bool(f);
    }

    bool load(const std::string& path) {
        std::ifstream f(path);
        std::string magic;
        int version = 0;
        size_t n = 0;
        if (!(f >> magic >> version >> n) || magic != "coreai-bpe" || version != 1 || n > 1000000) return false;
        std::vector<std::pair<int, int>> m(n);
        for (size_t i = 0; i < n; ++i)
            if (!(f >> m[i].first >> m[i].second) || m[i].first <= 0 || m[i].second <= 0 ||
                m[i].first >= BASE + int(i) || m[i].second >= BASE + int(i)) return false;
        merges = m;
        rank.clear();
        for (size_t i = 0; i < n; ++i) rank[pairKey(m[i].first, m[i].second)] = BASE + int(i);
        return true;
    }
};
