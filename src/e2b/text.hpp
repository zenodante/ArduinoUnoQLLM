#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "e2b/model_view.hpp"

namespace e2b {

struct ChatTurn {
    std::string role;     // "system", "user", "assistant" (mapped to "model")
    std::string content;
};

class Tokenizer {
public:
    void init(const ModelView &model);

    // Encode text; if add_bos is true, prepends BOS (2) unless text already starts with <bos>.
    std::vector<int32_t> encode(std::string_view text, bool add_bos = false) const;

    // Format text-only chat turns into Gemma 4 prompt string (thinking off by default).
    static std::string format_chat(const std::vector<ChatTurn> &turns,
                                   bool add_generation_prompt = true,
                                   bool enable_thinking = false);

    // Decode a single token to raw bytes (with ▁ -> ' ' and <0xXX> -> byte).
    std::string decode_token_bytes(int32_t id, bool skip_special = false) const;
    // Decode full token sequence to UTF-8 string.
    std::string decode(const std::vector<int32_t> &ids, bool skip_special = false) const;

    bool is_stop_token(int32_t id) const {
        return id == 1 || id == 106 || id == 50;  // <eos>, <turn|>, <|tool_response>
    }
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    size_t vocab_size() const { return tokens_.size(); }
    std::string_view token_str(int32_t id) const {
        return (id >= 0 && size_t(id) < tokens_.size()) ? tokens_[size_t(id)] : std::string_view{};
    }

private:
    struct TokenSlot {
        uint64_t hash = 0;
        int32_t id = -1;
    };
    struct MergeSlot {
        uint64_t key = 0;  // (uint64_t(a) << 32) | uint32_t(b), 0 is empty (pad+pad never merges)
        int32_t rank = -1;
        int32_t result = -1;
    };
    struct SpecialTok {
        std::string_view text;
        int32_t id;
    };

    std::vector<std::string_view> tokens_;
    std::vector<int32_t> types_;
    std::vector<TokenSlot> tok_table_;
    size_t tok_mask_ = 0;
    std::vector<MergeSlot> merge_table_;
    size_t merge_mask_ = 0;
    std::vector<SpecialTok> specials_;
    int32_t byte_token_base_ = 238;
    int32_t bos_id_ = 2;
    int32_t eos_id_ = 1;
    int32_t unk_id_ = 3;

    int32_t lookup_token(std::string_view sv) const;
    bool lookup_merge(int32_t a, int32_t b, int32_t &rank, int32_t &result) const;
    void encode_segment(std::string_view seg, std::vector<int32_t> &out) const;
};

// Buffers incomplete UTF-8 byte sequences across streamed tokens.
class Utf8StreamDecoder {
public:
    explicit Utf8StreamDecoder(const Tokenizer &tok, bool skip_special = true)
        : tok_(tok), skip_special_(skip_special) {}

    std::string push(int32_t id);
    std::string flush();

private:
    const Tokenizer &tok_;
    bool skip_special_;
    std::string pending_;
};

}  // namespace e2b
