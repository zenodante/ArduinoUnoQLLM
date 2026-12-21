#include "e2b/text.hpp"

#include <algorithm>
#include <cstring>
#include <queue>
#include <stdexcept>

namespace e2b {

namespace {

inline uint64_t fnv1a_64(std::string_view sv) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : sv) {
        h ^= uint64_t(c);
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

size_t utf8_char_len(unsigned char c) {
    if ((c & 0x80u) == 0) return 1;
    if ((c & 0xE0u) == 0xC0u) return 2;
    if ((c & 0xF0u) == 0xE0u) return 3;
    if ((c & 0xF8u) == 0xF0u) return 4;
    return 1;
}

int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

}  // namespace

void Tokenizer::init(const ModelView &model) {
    tokens_ = model.vocab_tokens();
    types_ = model.vocab_types();
    bos_id_ = model.meta().bos_id;
    eos_id_ = model.meta().eos_id;
    unk_id_ = model.meta().unk_id;

    if (tokens_.empty() || tokens_.size() != types_.size()) {
        throw std::runtime_error("invalid tokenizer metadata in GGUF");
    }

    // Build open-addressing token -> id hash table (512K slots for 262K vocab = ~50% load)
    size_t cap = 1;
    while (cap < tokens_.size() * 2) cap <<= 1;
    tok_table_.assign(cap, TokenSlot{0, -1});
    tok_mask_ = cap - 1;

    specials_.clear();
    for (size_t i = 0; i < tokens_.size(); ++i) {
        std::string_view sv = tokens_[i];
        uint64_t h = fnv1a_64(sv);
        size_t slot = size_t(h) & tok_mask_;
        while (tok_table_[slot].id != -1) {
            slot = (slot + 1) & tok_mask_;
        }
        tok_table_[slot] = TokenSlot{h, int32_t(i)};

        if (types_[i] == 3 || types_[i] == 4) {
            if (!sv.empty()) specials_.push_back({sv, int32_t(i)});
        }
    }
    // Sort specials longest-first for greedy matching
    std::sort(specials_.begin(), specials_.end(), [](const SpecialTok &a, const SpecialTok &b) {
        return a.text.size() > b.text.size();
    });

    // Verify byte fallback token base (<0x00>..<0xFF>)
    int32_t b0 = lookup_token("<0x00>");
    if (b0 < 0 || size_t(b0 + 255) >= tokens_.size() || tokens_[size_t(b0 + 255)] != "<0xFF>") {
        throw std::runtime_error("unexpected byte fallback token layout");
    }
    byte_token_base_ = b0;

    // Build compact merge hash table: (id_a, id_b) -> (rank, result_id)
    const auto &merges = model.vocab_merges();
    size_t mcap = 1;
    while (mcap < merges.size() * 2) mcap <<= 1;
    merge_table_.assign(mcap, MergeSlot{0, -1, -1});
    merge_mask_ = mcap - 1;

    std::string combined;
    combined.reserve(64);
    for (size_t rank = 0; rank < merges.size(); ++rank) {
        std::string_view m = merges[rank];
        size_t sp = m.find(' ');
        if (sp == std::string_view::npos) continue;
        std::string_view a_sv = m.substr(0, sp);
        std::string_view b_sv = m.substr(sp + 1);
        int32_t ida = lookup_token(a_sv);
        int32_t idb = lookup_token(b_sv);
        if (ida < 0 || idb < 0) continue;
        combined.assign(a_sv.data(), a_sv.size());
        combined.append(b_sv.data(), b_sv.size());
        int32_t idr = lookup_token(combined);
        if (idr < 0) continue;

        uint64_t key = (uint64_t(uint32_t(ida)) << 32) | uint64_t(uint32_t(idb));
        if (key == 0) continue;
        size_t slot = size_t(mix64(key)) & merge_mask_;
        while (merge_table_[slot].key != 0) {
            if (merge_table_[slot].key == key) break;  // keep first (lowest) rank
            slot = (slot + 1) & merge_mask_;
        }
        if (merge_table_[slot].key == 0) {
            merge_table_[slot] = MergeSlot{key, int32_t(rank), idr};
        }
    }
}

int32_t Tokenizer::lookup_token(std::string_view sv) const {
    uint64_t h = fnv1a_64(sv);
    size_t slot = size_t(h) & tok_mask_;
    while (tok_table_[slot].id != -1) {
        if (tok_table_[slot].hash == h && tokens_[size_t(tok_table_[slot].id)] == sv) {
            return tok_table_[slot].id;
        }
        slot = (slot + 1) & tok_mask_;
    }
    return -1;
}

bool Tokenizer::lookup_merge(int32_t a, int32_t b, int32_t &rank, int32_t &result) const {
    uint64_t key = (uint64_t(uint32_t(a)) << 32) | uint64_t(uint32_t(b));
    if (key == 0) return false;
    size_t slot = size_t(mix64(key)) & merge_mask_;
    while (merge_table_[slot].key != 0) {
        if (merge_table_[slot].key == key) {
            rank = merge_table_[slot].rank;
            result = merge_table_[slot].result;
            return true;
        }
        slot = (slot + 1) & merge_mask_;
    }
    return false;
}

void Tokenizer::encode_segment(std::string_view seg, std::vector<int32_t> &out) const {
    if (seg.empty()) return;

    // Normalizer: replace ' ' with '▁' (\xE2\x96\x81)
    std::string norm;
    norm.reserve(seg.size() + seg.size() / 4);
    for (char c : seg) {
        if (c == ' ') {
            norm.append("\xE2\x96\x81", 3);
        } else {
            norm.push_back(c);
        }
    }

    // Build initial symbol list (doubly linked list of token IDs)
    struct Node {
        int32_t id;
        int32_t prev;
        int32_t next;
        uint32_t ver;
        bool alive;
    };
    std::vector<Node> nodes;
    nodes.reserve(norm.size());

    auto push_sym = [&](int32_t id) {
        int32_t idx = int32_t(nodes.size());
        int32_t prev = idx - 1;
        nodes.push_back(Node{id, prev, -1, 0, true});
        if (prev >= 0) nodes[size_t(prev)].next = idx;
    };

    size_t pos = 0;
    while (pos < norm.size()) {
        size_t clen = utf8_char_len(static_cast<unsigned char>(norm[pos]));
        if (pos + clen > norm.size()) clen = norm.size() - pos;
        std::string_view ch(norm.data() + pos, clen);
        int32_t id = lookup_token(ch);
        if (id >= 0) {
            push_sym(id);
        } else {
            // Byte fallback
            for (size_t k = 0; k < clen; ++k) {
                uint8_t b = static_cast<uint8_t>(ch[k]);
                push_sym(byte_token_base_ + int32_t(b));
            }
        }
        pos += clen;
    }

    if (nodes.empty()) return;
    if (nodes.size() == 1) {
        out.push_back(nodes[0].id);
        return;
    }

    struct Cand {
        int32_t rank;
        int32_t left;
        int32_t right;
        uint32_t lver;
        uint32_t rver;
        int32_t result;
        bool operator>(const Cand &o) const {
            if (rank != o.rank) return rank > o.rank;
            return left > o.left;
        }
    };
    std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;

    auto try_push = [&](int32_t l, int32_t r) {
        if (l < 0 || r < 0) return;
        int32_t rank = 0, res = 0;
        if (lookup_merge(nodes[size_t(l)].id, nodes[size_t(r)].id, rank, res)) {
            pq.push(Cand{rank, l, r, nodes[size_t(l)].ver, nodes[size_t(r)].ver, res});
        }
    };

    for (int32_t i = 0; i + 1 < int32_t(nodes.size()); ++i) {
        try_push(i, i + 1);
    }

    while (!pq.empty()) {
        Cand c = pq.top();
        pq.pop();
        Node &ln = nodes[size_t(c.left)];
        Node &rn = nodes[size_t(c.right)];
        if (!ln.alive || !rn.alive || ln.next != c.right || ln.ver != c.lver || rn.ver != c.rver) {
            continue;
        }
        // Merge right into left
        ln.id = c.result;
        ln.ver++;
        ln.next = rn.next;
        rn.alive = false;
        if (ln.next >= 0) {
            nodes[size_t(ln.next)].prev = c.left;
        }
        if (ln.prev >= 0) try_push(ln.prev, c.left);
        if (ln.next >= 0) try_push(c.left, ln.next);
    }

    for (int32_t cur = 0; cur >= 0; cur = nodes[size_t(cur)].next) {
        if (nodes[size_t(cur)].alive) {
            out.push_back(nodes[size_t(cur)].id);
        }
    }
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool add_bos) const {
    std::vector<int32_t> out;
    out.reserve(text.size() / 2 + 8);
    if (add_bos && (text.size() < 5 || text.substr(0, 5) != "<bos>")) {
        out.push_back(bos_id_);
    }

    // Split on special tokens (verbatim match, greedy longest-first)
    size_t pos = 0;
    size_t seg_start = 0;
    while (pos < text.size()) {
        int32_t matched_id = -1;
        size_t matched_len = 0;
        // Quick first-char filter: all Gemma 4 specials start with '<'
        if (text[pos] == '<') {
            for (const auto &sp : specials_) {
                if (pos + sp.text.size() <= text.size() &&
                    text.substr(pos, sp.text.size()) == sp.text) {
                    matched_id = sp.id;
                    matched_len = sp.text.size();
                    break;
                }
            }
        }
        if (matched_id >= 0) {
            if (pos > seg_start) {
                encode_segment(text.substr(seg_start, pos - seg_start), out);
            }
            out.push_back(matched_id);
            pos += matched_len;
            seg_start = pos;
        } else {
            ++pos;
        }
    }
    if (pos > seg_start) {
        encode_segment(text.substr(seg_start, pos - seg_start), out);
    }
    return out;
}

std::string Tokenizer::format_chat(const std::vector<ChatTurn> &turns,
                                   bool add_generation_prompt,
                                   bool enable_thinking) {
    std::string s = "<bos>";
    for (const auto &t : turns) {
        std::string_view role = t.role;
        if (role == "assistant") role = "model";
        s += "<|turn>";
        s.append(role.data(), role.size());
        s += "\n";
        s += t.content;
        s += "<turn|>\n";
    }
    if (add_generation_prompt) {
        s += "<|turn>model\n";
        if (enable_thinking) {
            s += "<|channel>thought\n";
        }
    }
    return s;
}

std::string Tokenizer::decode_token_bytes(int32_t id, bool skip_special) const {
    if (id < 0 || size_t(id) >= tokens_.size()) return {};
    int32_t tt = types_[size_t(id)];
    if (skip_special && (tt == 3 || tt == 4)) return {};
    std::string_view sv = tokens_[size_t(id)];
    if (tt == 6 && sv.size() == 6 && sv[0] == '<' && sv[1] == '0' && sv[2] == 'x' && sv[5] == '>') {
        int hi = hex_val(sv[3]), lo = hex_val(sv[4]);
        if (hi >= 0 && lo >= 0) {
            char b = static_cast<char>((hi << 4) | lo);
            return std::string(1, b);
        }
    }
    std::string out;
    out.reserve(sv.size());
    for (size_t i = 0; i < sv.size();) {
        if (i + 3 <= sv.size() &&
            static_cast<unsigned char>(sv[i]) == 0xE2 &&
            static_cast<unsigned char>(sv[i + 1]) == 0x96 &&
            static_cast<unsigned char>(sv[i + 2]) == 0x81) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(sv[i]);
            ++i;
        }
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t> &ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) {
        out += decode_token_bytes(id, skip_special);
    }
    return out;
}

std::string Utf8StreamDecoder::push(int32_t id) {
    pending_ += tok_.decode_token_bytes(id, skip_special_);
    size_t valid_end = 0;
    size_t i = 0;
    while (i < pending_.size()) {
        unsigned char c = static_cast<unsigned char>(pending_[i]);
        size_t need = 1;
        if ((c & 0x80u) == 0) need = 1;
        else if ((c & 0xE0u) == 0xC0u) need = 2;
        else if ((c & 0xF0u) == 0xE0u) need = 3;
        else if ((c & 0xF8u) == 0xF0u) need = 4;
        else {
            // Invalid leading byte: emit replacement/pass through so stream never stalls
            ++i;
            valid_end = i;
            continue;
        }
        if (i + need > pending_.size()) {
            break;  // Wait for remaining continuation bytes
        }
        bool ok = true;
        for (size_t k = 1; k < need; ++k) {
            if ((static_cast<unsigned char>(pending_[i + k]) & 0xC0u) != 0x80u) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            ++i;
            valid_end = i;
            continue;
        }
        i += need;
        valid_end = i;
    }
    std::string ready = pending_.substr(0, valid_end);
    pending_.erase(0, valid_end);
    return ready;
}

std::string Utf8StreamDecoder::flush() {
    std::string rem;
    rem.swap(pending_);
    return rem;
}

}  // namespace e2b
