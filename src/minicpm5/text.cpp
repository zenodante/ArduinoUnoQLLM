#include "minicpm5/text.hpp"

#include <algorithm>
#include <cstring>
#include <queue>
#include <stdexcept>

namespace minicpm5 {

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

inline std::string cp_to_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80u) {
        s.push_back(char(cp));
    } else if (cp < 0x800u) {
        s.push_back(char(0xC0u | (cp >> 6)));
        s.push_back(char(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        s.push_back(char(0xE0u | (cp >> 12)));
        s.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
        s.push_back(char(0x80u | (cp & 0x3Fu)));
    } else {
        s.push_back(char(0xF0u | (cp >> 18)));
        s.push_back(char(0x80u | ((cp >> 12) & 0x3Fu)));
        s.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
        s.push_back(char(0x80u | (cp & 0x3Fu)));
    }
    return s;
}

inline size_t decode_utf8_cp(const char *s, size_t len, uint32_t &cp) {
    if (len == 0) { cp = 0; return 0; }
    unsigned char c0 = static_cast<unsigned char>(s[0]);
    if (c0 < 0x80u) { cp = c0; return 1; }
    if ((c0 & 0xE0u) == 0xC0u && len >= 2) {
        unsigned char c1 = static_cast<unsigned char>(s[1]);
        if ((c1 & 0xC0u) == 0x80u) {
            cp = ((uint32_t(c0 & 0x1Fu) << 6) | uint32_t(c1 & 0x3Fu));
            return 2;
        }
    }
    if ((c0 & 0xF0u) == 0xE0u && len >= 3) {
        unsigned char c1 = static_cast<unsigned char>(s[1]);
        unsigned char c2 = static_cast<unsigned char>(s[2]);
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u) {
            cp = (uint32_t(c0 & 0x0Fu) << 12) | (uint32_t(c1 & 0x3Fu) << 6) | uint32_t(c2 & 0x3Fu);
            return 3;
        }
    }
    if ((c0 & 0xF8u) == 0xF0u && len >= 4) {
        unsigned char c1 = static_cast<unsigned char>(s[1]);
        unsigned char c2 = static_cast<unsigned char>(s[2]);
        unsigned char c3 = static_cast<unsigned char>(s[3]);
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u && (c3 & 0xC0u) == 0x80u) {
            cp = (uint32_t(c0 & 0x07u) << 18) | (uint32_t(c1 & 0x3Fu) << 12) |
                 (uint32_t(c2 & 0x3Fu) << 6) | uint32_t(c3 & 0x3Fu);
            return 4;
        }
    }
    cp = c0;
    return 1;
}

inline bool is_unicode_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp == 0x00B2u || cp == 0x00B3u || cp == 0x00B9u || (cp >= 0x00BCu && cp <= 0x00BEu)) return true;
    if (cp >= 0x0660u && cp <= 0x0669u) return true;
    if (cp >= 0x06F0u && cp <= 0x06F9u) return true;
    if (cp >= 0x0966u && cp <= 0x096Fu) return true;
    if (cp >= 0x2070u && cp <= 0x2079u) return true;
    if (cp >= 0x2080u && cp <= 0x2089u) return true;
    if (cp >= 0x2150u && cp <= 0x2189u) return true;
    if (cp >= 0x2460u && cp <= 0x249Bu) return true;
    if (cp >= 0xFF10u && cp <= 0xFF19u) return true;  // Fullwidth digits
    return false;
}

inline bool is_unicode_space(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v') return true;
    if (cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u || cp == 0x2028u || cp == 0x2029u ||
        cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) return true;
    if (cp >= 0x2000u && cp <= 0x200Au) return true;
    return false;
}

inline bool is_unicode_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80u) return false;
    if ((cp >= 0x00C0u && cp <= 0x02AFu && cp != 0x00D7u && cp != 0x00F7u) ||
        cp == 0x00AAu || cp == 0x00B5u || cp == 0x00BAu) return true;
    if (cp >= 0x0370u && cp <= 0x052Fu) return true;  // Greek, Cyrillic
    if (cp >= 0x0531u && cp <= 0x0587u) return true;  // Armenian
    if (cp >= 0x05D0u && cp <= 0x05EAu) return true;  // Hebrew
    if (cp >= 0x0620u && cp <= 0x064Au) return true;  // Arabic
    if (cp >= 0x0904u && cp <= 0x0939u) return true;  // Devanagari
    if (cp >= 0x0E01u && cp <= 0x0E30u) return true;  // Thai
    if (cp >= 0x1100u && cp <= 0x11FFu) return true;  // Hangul Jamo
    if (cp >= 0x1E00u && cp <= 0x1FFFu) return true;  // Latin/Greek Extended
    if (cp >= 0x3041u && cp <= 0x3096u) return true;  // Hiragana
    if (cp >= 0x30A1u && cp <= 0x30FAu) return true;  // Katakana
    if (cp == 0x3005u || cp == 0x3006u || cp == 0x30FCu) return true;
    if (cp >= 0x3105u && cp <= 0x318Eu) return true;  // Bopomofo / Hangul Compat
    if (cp >= 0x3400u && cp <= 0x4DBFu) return true;  // CJK Ext A
    if (cp >= 0x4E00u && cp <= 0x9FFFu) return true;  // CJK Unified Ideographs
    if (cp >= 0xAC00u && cp <= 0xD7A3u) return true;  // Hangul Syllables
    if (cp >= 0xF900u && cp <= 0xFAFFu) return true;  // CJK Compat Ideographs
    if ((cp >= 0xFF21u && cp <= 0xFF3Au) || (cp >= 0xFF41u && cp <= 0xFF5Au)) return true;  // Fullwidth Latin
    if (cp >= 0xFF66u && cp <= 0xFF9Fu) return true;  // Halfwidth Katakana
    if (cp >= 0x20000u && cp <= 0x2EE5Fu) return true;  // CJK Ext B..I
    return false;
}

inline uint32_t ascii_lower(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') ? (cp + 32u) : cp;
}

inline size_t utf8_char_len(unsigned char c) {
    if ((c & 0x80u) == 0) return 1;
    if ((c & 0xE0u) == 0xC0u) return 2;
    if ((c & 0xF0u) == 0xE0u) return 3;
    if ((c & 0xF8u) == 0xF0u) return 4;
    return 1;
}

}  // namespace

void Tokenizer::init(const ModelView &model) {
    tokens_ = model.vocab_tokens();
    types_ = model.vocab_types();
    bos_id_ = model.meta().bos_id;
    eos_id_ = model.meta().eos_id;
    im_end_id_ = model.meta().im_end_id;
    unk_id_ = model.meta().unk_id;

    if (tokens_.empty() || tokens_.size() != types_.size()) {
        throw std::runtime_error("invalid MiniCPM5 tokenizer metadata in GGUF");
    }

    // Build GPT-2 ByteLevel mapping tables
    cp_to_byte_.fill(-1);
    std::array<bool, 256> direct{};
    for (int b = 33; b <= 126; ++b) direct[size_t(b)] = true;
    for (int b = 161; b <= 172; ++b) direct[size_t(b)] = true;
    for (int b = 174; b <= 255; ++b) direct[size_t(b)] = true;
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[size_t(b)] ? uint32_t(b) : uint32_t(256 + extra++);
        byte_to_utf8_[size_t(b)] = cp_to_utf8(cp);
        cp_to_byte_[size_t(cp)] = b;
    }

    // Open-addressing token lookup table
    size_t cap = 1;
    while (cap < tokens_.size() * 2) cap <<= 1;
    tok_table_.assign(cap, TokenSlot{0, -1});
    tok_mask_ = cap - 1;

    specials_.clear();
    special_first_byte_.fill(false);
    for (size_t i = 0; i < tokens_.size(); ++i) {
        std::string_view sv = tokens_[i];
        uint64_t h = fnv1a_64(sv);
        size_t slot = size_t(h) & tok_mask_;
        while (tok_table_[slot].id != -1) {
            slot = (slot + 1) & tok_mask_;
        }
        tok_table_[slot] = TokenSlot{h, int32_t(i)};

        if ((types_[i] == 3 || types_[i] == 4) && !sv.empty()) {
            specials_.push_back({sv, int32_t(i)});
            special_first_byte_[static_cast<unsigned char>(sv[0])] = true;
        }
    }
    // Sort special/added tokens longest-first for greedy matching
    std::sort(specials_.begin(), specials_.end(), [](const SpecialTok &a, const SpecialTok &b) {
        if (a.text.size() != b.text.size()) return a.text.size() > b.text.size();
        return a.id < b.id;
    });

    // Build merge rank table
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
            if (merge_table_[slot].key == key) break;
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

bool Tokenizer::lookup_merge(int32_t a, int32_t b, int32_t &rank, int32_t &res) const {
    uint64_t key = (uint64_t(uint32_t(a)) << 32) | uint64_t(uint32_t(b));
    if (key == 0) return false;
    size_t slot = size_t(mix64(key)) & merge_mask_;
    while (merge_table_[slot].key != 0) {
        if (merge_table_[slot].key == key) {
            rank = merge_table_[slot].rank;
            res = merge_table_[slot].result_id;
            return true;
        }
        slot = (slot + 1) & merge_mask_;
    }
    return false;
}

void Tokenizer::encode_bpe_piece(std::string_view raw_bytes, std::vector<int32_t> &out) const {
    if (raw_bytes.empty()) return;

    struct Node {
        int32_t id;
        int32_t prev;
        int32_t next;
        uint32_t ver;
        bool alive;
    };
    std::vector<Node> nodes;
    nodes.reserve(raw_bytes.size());

    for (unsigned char b : raw_bytes) {
        int32_t id = lookup_token(byte_to_utf8_[size_t(b)]);
        if (id < 0) id = unk_id_;
        int32_t idx = int32_t(nodes.size());
        nodes.push_back(Node{id, idx - 1, -1, 0, true});
        if (idx > 0) nodes[size_t(idx - 1)].next = idx;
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

    for (int32_t i = 0; i + 1 < int32_t(nodes.size()); ++i) try_push(i, i + 1);

    while (!pq.empty()) {
        Cand c = pq.top();
        pq.pop();
        Node &ln = nodes[size_t(c.left)];
        Node &rn = nodes[size_t(c.right)];
        if (!ln.alive || !rn.alive || ln.next != c.right || ln.ver != c.lver || rn.ver != c.rver) {
            continue;
        }
        ln.id = c.result;
        ln.ver++;
        ln.next = rn.next;
        rn.alive = false;
        if (rn.next >= 0) nodes[size_t(rn.next)].prev = c.left;
        if (ln.prev >= 0) try_push(ln.prev, c.left);
        if (ln.next >= 0) try_push(c.left, ln.next);
    }

    for (int32_t i = 0; i >= 0; i = nodes[size_t(i)].next) {
        if (nodes[size_t(i)].alive) out.push_back(nodes[size_t(i)].id);
    }
}

void Tokenizer::encode_normal_segment(std::string_view seg, std::vector<int32_t> &out) const {
    if (seg.empty()) return;

    // Decode UTF-8 codepoints and byte offsets
    std::vector<uint32_t> cps;
    std::vector<size_t> boff;
    cps.reserve(seg.size());
    boff.reserve(seg.size() + 1);
    for (size_t pos = 0; pos < seg.size();) {
        boff.push_back(pos);
        uint32_t cp = 0;
        size_t adv = decode_utf8_cp(seg.data() + pos, seg.size() - pos, cp);
        cps.push_back(cp);
        pos += adv;
    }
    boff.push_back(seg.size());

    // Stage 1: Isolated Split(\p{N}{1,3})
    // Splits the segment into alternating non-digit runs and 1..3-digit chunks.
    auto run_stage2 = [&](size_t s_begin, size_t s_end) {
        size_t i = s_begin;
        while (i < s_end) {
            uint32_t c0 = cps[i];
            size_t j = i;

            // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (c0 == '\'' && i + 1 < s_end) {
                uint32_t c1 = ascii_lower(cps[i + 1]);
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    j = i + 2;
                } else if (i + 2 < s_end) {
                    uint32_t c2 = ascii_lower(cps[i + 2]);
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                        j = i + 3;
                    }
                }
            }

            // 2. [^\r\n\p{L}\p{N}]?\p{L}+
            if (j == i) {
                if (is_unicode_letter(c0)) {
                    j = i + 1;
                    while (j < s_end && is_unicode_letter(cps[j])) ++j;
                } else if (c0 != '\r' && c0 != '\n' && !is_unicode_number(c0) &&
                           i + 1 < s_end && is_unicode_letter(cps[i + 1])) {
                    j = i + 2;
                    while (j < s_end && is_unicode_letter(cps[j])) ++j;
                }
            }

            // 3. \p{N}+
            if (j == i && is_unicode_number(c0)) {
                j = i + 1;
                while (j < s_end && is_unicode_number(cps[j])) ++j;
            }

            // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
            if (j == i) {
                size_t p = i;
                if (c0 == ' ' && i + 1 < s_end &&
                    !is_unicode_space(cps[i + 1]) && !is_unicode_letter(cps[i + 1]) && !is_unicode_number(cps[i + 1])) {
                    p = i + 1;
                }
                if (p < s_end && !is_unicode_space(cps[p]) && !is_unicode_letter(cps[p]) && !is_unicode_number(cps[p])) {
                    j = p + 1;
                    while (j < s_end && !is_unicode_space(cps[j]) && !is_unicode_letter(cps[j]) &&
                           !is_unicode_number(cps[j])) {
                        ++j;
                    }
                    while (j < s_end && (cps[j] == '\r' || cps[j] == '\n')) ++j;
                }
            }

            // 5. \s*[\r\n]+ | 6. \s+(?!\S) | 7. \s+
            if (j == i && is_unicode_space(c0)) {
                size_t ws_end = i;
                size_t last_nl = std::string::npos;
                while (ws_end < s_end && is_unicode_space(cps[ws_end])) {
                    if (cps[ws_end] == '\r' || cps[ws_end] == '\n') last_nl = ws_end;
                    ++ws_end;
                }
                if (last_nl != std::string::npos) {
                    j = last_nl + 1;  // Branch 5: \s*[\r\n]+
                } else if (ws_end == s_end) {
                    j = ws_end;       // Branch 6: trailing \s+(?!\S)
                } else if (ws_end - i > 1) {
                    j = ws_end - 1;   // Branch 6: leave final space before \S
                } else {
                    j = ws_end;       // Branch 7: single \s+
                }
            }

            if (j == i) j = i + 1;  // Fallback safety
            encode_bpe_piece(seg.substr(boff[i], boff[j] - boff[i]), out);
            i = j;
        }
    };

    const size_t N = cps.size();
    size_t pos = 0;
    while (pos < N) {
        if (is_unicode_number(cps[pos])) {
            size_t cnt = 0;
            while (pos + cnt < N && cnt < 3 && is_unicode_number(cps[pos + cnt])) ++cnt;
            run_stage2(pos, pos + cnt);
            pos += cnt;
        } else {
            size_t s0 = pos;
            while (pos < N && !is_unicode_number(cps[pos])) ++pos;
            run_stage2(s0, pos);
        }
    }
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool add_bos) const {
    std::vector<int32_t> out;
    if (add_bos) out.push_back(bos_id_);

    size_t pos = 0;
    size_t seg_start = 0;
    while (pos < text.size()) {
        int32_t matched_id = -1;
        size_t matched_len = 0;
        if (special_first_byte_[static_cast<unsigned char>(text[pos])]) {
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
                encode_normal_segment(text.substr(seg_start, pos - seg_start), out);
            }
            out.push_back(matched_id);
            pos += matched_len;
            seg_start = pos;
        } else {
            ++pos;
        }
    }
    if (pos > seg_start) {
        encode_normal_segment(text.substr(seg_start, pos - seg_start), out);
    }
    return out;
}

std::string Tokenizer::format_chat(const std::vector<ChatTurn> &turns,
                                   bool add_generation_prompt,
                                   bool enable_thinking) {
    std::string s = "<s>";
    for (size_t idx = 0; idx < turns.size(); ++idx) {
        const auto &t = turns[idx];
        if (t.role == "system" && idx == 0) {
            s += "<|im_start|>system\n";
            s += t.content;
            s += "<|im_end|>\n";
        } else if (t.role == "user" || t.role == "system") {
            s += "<|im_start|>";
            s += t.role;
            s += "\n";
            s += t.content;
            s += "<|im_end|>\n";
        } else if (t.role == "assistant") {
            s += "<|im_start|>assistant\n";
            if (t.content.find("<think>") == std::string::npos &&
                t.content.find("</think>") == std::string::npos) {
                s += "<think>\n\n</think>\n\n";
            }
            s += t.content;
            s += "<|im_end|>\n";
        } else if (t.role == "tool") {
            s += "<|im_start|>user\n<tool_response>\n";
            s += t.content;
            s += "\n</tool_response><|im_end|>\n";
        }
    }
    if (add_generation_prompt) {
        s += "<|im_start|>assistant\n";
        if (enable_thinking) {
            s += "<think>\n";
        } else {
            s += "<think>\n\n</think>\n\n";
        }
    }
    return s;
}

std::string Tokenizer::decode_token_bytes(int32_t id, bool skip_special) const {
    if (id < 0 || size_t(id) >= tokens_.size()) return {};
    int32_t tt = types_[size_t(id)];
    if (tt == 3) {
        return skip_special ? std::string{} : std::string(tokens_[size_t(id)]);
    }
    if (tt == 4) {
        // <think> / </think> are user-defined non-special tokens in MiniCPM5
        return std::string(tokens_[size_t(id)]);
    }
    std::string_view sv = tokens_[size_t(id)];
    std::string out;
    out.reserve(sv.size());
    for (size_t i = 0; i < sv.size();) {
        uint32_t cp = 0;
        size_t adv = decode_utf8_cp(sv.data() + i, sv.size() - i, cp);
        if (cp < cp_to_byte_.size() && cp_to_byte_[size_t(cp)] >= 0) {
            out.push_back(static_cast<char>(cp_to_byte_[size_t(cp)]));
        } else {
            out.append(sv.data() + i, adv);
        }
        i += adv;
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t> &ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) out += decode_token_bytes(id, skip_special);
    return out;
}

std::string Utf8StreamDecoder::push(int32_t id) {
    pending_ += tok_.decode_token_bytes(id, skip_special_);
    size_t valid_end = 0;
    size_t i = 0;
    while (i < pending_.size()) {
        unsigned char c = static_cast<unsigned char>(pending_[i]);
        size_t need = utf8_char_len(c);
        if ((c & 0xC0u) == 0x80u || (c >= 0xF8u)) {
            ++i;
            valid_end = i;
            continue;
        }
        if (i + need > pending_.size()) break;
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

}  // namespace minicpm5
