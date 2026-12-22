#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "minicpm5/model_view.hpp"

namespace minicpm5 {

struct ChatTurn {
    std::string role;     // "system", "user", "assistant", "tool"
    std::string content;
};

class Tokenizer {
public:
    void init(const ModelView &model);

    // Encode text using exact MiniCPM5 ByteLevel BPE (specials -> \p{N}{1,3} -> Unicode regex -> BPE).
    std::vector<int32_t> encode(std::string_view text, bool add_bos = false) const;
    std::string decode_token_bytes(int32_t id, bool skip_special = true) const;
    std::string decode(const std::vector<int32_t> &ids, bool skip_special = true) const;

    // Official MiniCPM5-2B chat template (revision d51d4c6).
    // Prepends <s> explicitly; defaults to enable_thinking = false.
    static std::string format_chat(const std::vector<ChatTurn> &turns,
                                   bool add_generation_prompt = true,
                                   bool enable_thinking = false);

    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int32_t unk_id() const { return unk_id_; }
    size_t vocab_size() const { return tokens_.size(); }

    bool is_stop_token(int32_t id) const {
        return id == eos_id_ || id == im_end_id_;
    }

    int32_t lookup_token(std::string_view sv) const;

private:
    struct TokenSlot {
        uint64_t hash;
        int32_t id;
    };
    struct MergeSlot {
        uint64_t key;
        int32_t rank;
        int32_t result_id;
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
    std::array<bool, 256> special_first_byte_{};

    // GPT-2 ByteLevel tables
    std::array<std::string, 256> byte_to_utf8_{};
    std::array<int, 512> cp_to_byte_{};

    int32_t bos_id_ = 0;
    int32_t eos_id_ = 1;
    int32_t im_end_id_ = 130073;
    int32_t unk_id_ = 130074;

    bool lookup_merge(int32_t a, int32_t b, int32_t &rank, int32_t &res) const;
    void encode_normal_segment(std::string_view seg, std::vector<int32_t> &out) const;
    void encode_bpe_piece(std::string_view raw_bytes, std::vector<int32_t> &out) const;
};

class Utf8StreamDecoder {
public:
    explicit Utf8StreamDecoder(const Tokenizer &tok, bool skip_special = true)
        : tok_(tok), skip_special_(skip_special) {}

    std::string push(int32_t id);
    std::string flush();

private:
    const Tokenizer &tok_;
    bool skip_special_ = true;
    std::string pending_;
};

}  // namespace minicpm5
