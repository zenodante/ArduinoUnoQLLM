#include "lfm3/text.hpp"

#include <algorithm>
#include <cstring>
#include <queue>
#include <stdexcept>

namespace lfm3 {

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
    if (cp >= 0xFF10u && cp <= 0xFF19u) return true;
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
    if (cp >= 0x02B0u && cp <= 0x02C1u) return true;
    if (cp >= 0x0370u && cp <= 0x052Fu && cp != 0x037Eu && cp != 0x0387u) return true;
    if (cp >= 0x0531u && cp <= 0x0587u) return true;
    if (cp >= 0x05D0u && cp <= 0x05EAu) return true;
    if (cp >= 0x0620u && cp <= 0x064Au) return true;
    if (cp >= 0x066Eu && cp <= 0x06D3u) return true;
    if (cp >= 0x0904u && cp <= 0x0939u) return true;
    if (cp >= 0x0958u && cp <= 0x0961u) return true;
    if (cp >= 0x0E01u && cp <= 0x0E30u) return true;
    if (cp >= 0x1100u && cp <= 0x11FFu) return true;
    if (cp >= 0x1E00u && cp <= 0x1FFFu) return true;
    if (cp >= 0x3041u && cp <= 0x3096u) return true;
    if (cp >= 0x30A1u && cp <= 0x30FAu) return true;
    if (cp == 0x3005u || cp == 0x3006u || cp == 0x3031u || cp == 0x3032u || cp == 0x30FCu) return true;
    if (cp >= 0x3105u && cp <= 0x318Eu) return true;
    if (cp >= 0x3400u && cp <= 0x4DBFu) return true;
    if (cp >= 0x4E00u && cp <= 0x9FFFu) return true;
    if (cp >= 0xAC00u && cp <= 0xD7A3u) return true;
    if (cp >= 0xF900u && cp <= 0xFAFFu) return true;
    if ((cp >= 0xFF21u && cp <= 0xFF3Au) || (cp >= 0xFF41u && cp <= 0xFF5Au)) return true;
    if (cp >= 0xFF66u && cp <= 0xFF9Fu) return true;
    if (cp >= 0x20000u && cp <= 0x2EE5Fu) return true;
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

inline std::string trim_ws(std::string_view sv) {
    size_t b = 0, e = sv.size();
    while (b < e && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\n' || sv[b] == '\r')) ++b;
    while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\n' || sv[e - 1] == '\r')) --e;
    return std::string(sv.substr(b, e - b));
}

inline std::string render_tool_calls_block(const std::vector<ToolCall> &calls) {
    std::string out;
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) out += "\n\n";
        out += "<tool_call>\n<function=";
        out += calls[i].name;
        out += ">\n";
        for (const auto &p : calls[i].params) {
            out += "<parameter=";
            out += p.key;
            out += ">\n";
            out += p.value;
            out += "\n</parameter>\n";
        }
        out += "</function>\n</tool_call>";
    }
    return out;
}

}  // namespace

void Tokenizer::init(const ModelView &model) {
    tokens_ = model.vocab_tokens();
    types_ = model.vocab_types();
    bos_id_ = model.meta().bos_id;
    eos_id_ = model.meta().eos_id;
    pad_id_ = model.meta().pad_id;
    im_start_id_ = model.meta().im_start_id;
    im_end_id_ = model.meta().im_end_id;
    think_start_id_ = model.meta().think_start_id;
    think_end_id_ = model.meta().think_end_id;

    if (tokens_.empty() || tokens_.size() != types_.size()) {
        throw std::runtime_error("invalid LFM3 tokenizer metadata in GGUF");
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

    // Open-addressing token lookup table (skip unused type==5 slots)
    size_t cap = 1;
    while (cap < tokens_.size() * 2) cap <<= 1;
    tok_table_.assign(cap, TokenSlot{0, -1});
    tok_mask_ = cap - 1;

    specials_.clear();
    special_first_byte_.fill(false);
    for (size_t i = 0; i < tokens_.size(); ++i) {
        if (types_[i] == 5) continue;  // UNUSED padding slot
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

    // Sort added/special tokens longest-first for greedy matching
    std::sort(specials_.begin(), specials_.end(), [](const SpecialTok &a, const SpecialTok &b) {
        if (a.text.size() != b.text.size()) return a.text.size() > b.text.size();
        return a.id < b.id;
    });

    // Precompute single-byte token IDs
    for (int b = 0; b < 256; ++b) {
        byte_to_id_[size_t(b)] = lookup_normal_token(byte_to_utf8_[size_t(b)]);
    }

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
        int32_t ida = lookup_normal_token(a_sv);
        int32_t idb = lookup_normal_token(b_sv);
        if (ida < 0 || idb < 0) continue;
        combined.assign(a_sv.data(), a_sv.size());
        combined.append(b_sv.data(), b_sv.size());
        int32_t idr = lookup_normal_token(combined);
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

int32_t Tokenizer::lookup_normal_token(std::string_view sv) const {
    uint64_t h = fnv1a_64(sv);
    size_t slot = size_t(h) & tok_mask_;
    while (tok_table_[slot].id != -1) {
        int32_t id = tok_table_[slot].id;
        if (tok_table_[slot].hash == h && types_[size_t(id)] == 1 && tokens_[size_t(id)] == sv) {
            return id;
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

    // LFM3 tokenizer.json sets ignore_merges=true:
    // If the entire ByteLevel-encoded piece exists directly in the normal vocab, emit it immediately!
    std::string bl;
    bl.reserve(raw_bytes.size() * 2);
    for (unsigned char b : raw_bytes) {
        bl += byte_to_utf8_[size_t(b)];
    }
    int32_t whole_id = lookup_normal_token(bl);
    if (whole_id >= 0) {
        out.push_back(whole_id);
        return;
    }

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
        int32_t id = byte_to_id_[size_t(b)];
        if (id < 0) continue;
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

    // Exact LFM3 / pre=lfm2 single-pass regex alternation:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    const size_t N = cps.size();
    size_t i = 0;
    while (i < N) {
        uint32_t c0 = cps[i];
        size_t j = i;

        // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (c0 == '\'' && i + 1 < N) {
            uint32_t c1 = ascii_lower(cps[i + 1]);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                j = i + 2;
            } else if (i + 2 < N) {
                uint32_t c2 = ascii_lower(cps[i + 2]);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    j = i + 3;
                }
            }
        }

        // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
        if (j == i) {
            if (is_unicode_letter(c0)) {
                j = i + 1;
                while (j < N && is_unicode_letter(cps[j])) ++j;
            } else if (c0 != '\r' && c0 != '\n' && !is_unicode_number(c0) &&
                       i + 1 < N && is_unicode_letter(cps[i + 1])) {
                j = i + 2;
                while (j < N && is_unicode_letter(cps[j])) ++j;
            }
        }

        // Branch 3: \p{N}{1,3}
        if (j == i && is_unicode_number(c0)) {
            j = i + 1;
            while (j < N && (j - i) < 3 && is_unicode_number(cps[j])) ++j;
        }

        // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
        if (j == i) {
            size_t p = i;
            if (c0 == ' ' && i + 1 < N &&
                !is_unicode_space(cps[i + 1]) && !is_unicode_letter(cps[i + 1]) && !is_unicode_number(cps[i + 1])) {
                p = i + 1;
            }
            if (p < N && !is_unicode_space(cps[p]) && !is_unicode_letter(cps[p]) && !is_unicode_number(cps[p])) {
                j = p + 1;
                while (j < N && !is_unicode_space(cps[j]) && !is_unicode_letter(cps[j]) &&
                       !is_unicode_number(cps[j])) {
                    ++j;
                }
                while (j < N && (cps[j] == '\r' || cps[j] == '\n')) ++j;
            }
        }

        // Branch 5: \s*[\r\n]+ | Branch 6: \s+(?!\S) | Branch 7: \s+
        if (j == i && is_unicode_space(c0)) {
            size_t ws_end = i;
            size_t last_nl = std::string::npos;
            while (ws_end < N && is_unicode_space(cps[ws_end])) {
                if (cps[ws_end] == '\r' || cps[ws_end] == '\n') last_nl = ws_end;
                ++ws_end;
            }
            if (last_nl != std::string::npos) {
                j = last_nl + 1;
            } else if (ws_end == N) {
                j = ws_end;
            } else if (ws_end - i > 1) {
                j = ws_end - 1;
            } else {
                j = ws_end;
            }
        }

        if (j == i) j = i + 1;
        encode_bpe_piece(seg.substr(boff[i], boff[j] - boff[i]), out);
        i = j;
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
                                   const ChatTemplateOptions &opts) {
    // Matches the built-in GGUF chat_template (sha256 f45005c50cd2a973...)
    std::string s = "<|startoftext|>";

    size_t start_idx = 0;
    std::string system_prompt;
    if (!turns.empty() && turns[0].role == "system") {
        system_prompt = turns[0].content;
        start_idx = 1;
    }
    if (!opts.tools_json.empty()) {
        if (!system_prompt.empty()) system_prompt += "\n\n";
        system_prompt += "<tools>\n";
        for (size_t i = 0; i < opts.tools_json.size(); ++i) {
            if (i > 0) system_prompt += "\n";
            system_prompt += opts.tools_json[i];
        }
        system_prompt += "\n</tools>";
    }
    if (!system_prompt.empty()) {
        s += "<|im_start|>system\n";
        s += system_prompt;
        s += "<|im_end|>\n";
    }

    int last_user_index = -1;
    for (size_t idx = start_idx; idx < turns.size(); ++idx) {
        if (turns[idx].role == "user") {
            last_user_index = int(idx - start_idx);
        }
    }

    for (size_t idx = start_idx; idx < turns.size(); ++idx) {
        const auto &m = turns[idx];
        const int rel_idx = int(idx - start_idx);
        s += "<|im_start|>";
        s += m.role;
        s += "\n";
        if (m.role == "assistant") {
            const bool keep_thinking = opts.preserve_thinking || (rel_idx > last_user_index);
            if (m.has_thinking && keep_thinking) {
                s += "<think>";
                s += m.thinking;
                s += "</think>";
            } else if (keep_thinking && m.content.find("</think>") == std::string::npos) {
                s += "<think></think>";
            }
            std::string content = m.content;
            if (!keep_thinking) {
                size_t p = content.rfind("</think>");
                if (p != std::string::npos) {
                    content = trim_ws(std::string_view(content).substr(p + 8));
                }
                content = "<think></think>" + content;
            }
            s += content;
            if (!m.tool_calls.empty()) {
                s += render_tool_calls_block(m.tool_calls);
            }
            s += "<|im_end|>\n";
        } else if (m.role == "tool") {
            if (m.content.find("<tool_response>") != std::string::npos) {
                s += m.content;
            } else {
                s += "<tool_response>\n";
                s += m.content;
                s += "\n</tool_response>";
            }
            s += "<|im_end|>\n";
        } else {
            s += m.content;
            s += "<|im_end|>\n";
        }
    }

    if (opts.add_generation_prompt) {
        s += "<|im_start|>assistant\n";
        if (opts.enable_thinking) {
            s += "<think>";
        } else {
            s += "<think></think>";
        }
    }
    return s;
}

std::string Tokenizer::format_chat(const std::vector<ChatTurn> &turns,
                                   bool add_generation_prompt,
                                   bool enable_thinking,
                                   bool preserve_thinking) {
    ChatTemplateOptions opts;
    opts.add_generation_prompt = add_generation_prompt;
    opts.enable_thinking = enable_thinking;
    opts.preserve_thinking = preserve_thinking;
    return format_chat(turns, opts);
}

std::vector<ToolCall> Tokenizer::parse_tool_calls(std::string_view text) {
    std::vector<ToolCall> calls;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t tc_start = text.find("<tool_call>", pos);
        if (tc_start == std::string_view::npos) break;
        size_t tc_end = text.find("</tool_call>", tc_start + 11);
        if (tc_end == std::string_view::npos) break;
        std::string_view body = text.substr(tc_start + 11, tc_end - (tc_start + 11));
        pos = tc_end + 12;

        size_t fn_pos = body.find("<function=");
        if (fn_pos == std::string_view::npos) continue;
        size_t fn_gt = body.find('>', fn_pos + 10);
        if (fn_gt == std::string_view::npos) continue;
        ToolCall tc;
        tc.name = std::string(body.substr(fn_pos + 10, fn_gt - (fn_pos + 10)));

        size_t fn_end = body.find("</function>", fn_gt + 1);
        std::string_view fn_body = (fn_end == std::string_view::npos)
                                       ? body.substr(fn_gt + 1)
                                       : body.substr(fn_gt + 1, fn_end - (fn_gt + 1));

        size_t ppos = 0;
        while (ppos < fn_body.size()) {
            size_t ps = fn_body.find("<parameter=", ppos);
            if (ps == std::string_view::npos) break;
            size_t pgt = fn_body.find('>', ps + 11);
            if (pgt == std::string_view::npos) break;
            std::string key(fn_body.substr(ps + 11, pgt - (ps + 11)));
            size_t pe = fn_body.find("</parameter>", pgt + 1);
            if (pe == std::string_view::npos) break;
            std::string_view val = fn_body.substr(pgt + 1, pe - (pgt + 1));
            if (!val.empty() && val.front() == '\n') val.remove_prefix(1);
            if (!val.empty() && val.back() == '\n') val.remove_suffix(1);
            tc.params.push_back({std::move(key), std::string(val)});
            ppos = pe + 12;
        }
        calls.push_back(std::move(tc));
    }
    return calls;
}

std::string Tokenizer::decode_token_bytes(int32_t id, bool skip_special) const {
    if (id < 0 || size_t(id) >= tokens_.size()) return {};
    int32_t tt = types_[size_t(id)];
    if (tt == 5) return {};
    if (tt == 3) {
        return skip_special ? std::string{} : std::string(tokens_[size_t(id)]);
    }
    if (tt == 4) {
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

}  // namespace lfm3
