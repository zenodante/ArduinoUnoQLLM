#pragma once

#include <cstddef>
#include <cstdint>

#include "kernels/scalar/dequant.hpp"
#include "kernels/scalar/minicpm5_quant.hpp"

namespace lfm3::scalar {

// Reuse proven IEEE-754 FP16 <-> FP32, Q4_0, Q6_K from Gemma E2B
// and Q4_K from MiniCPM5 with zero duplication.
using ::e2b::scalar::fp16_to_f32;
using ::e2b::scalar::f32_to_fp16;
using ::e2b::scalar::read_u16_le;

using ::e2b::scalar::dequant_q4_0_block;
using ::e2b::scalar::dequant_q4_0_row;
using ::e2b::scalar::dot_q4_0_f32;

using ::e2b::scalar::dequant_q6_k_block;
using ::e2b::scalar::dequant_q6_k_row;
using ::e2b::scalar::dot_q6_k_f32;

using ::e2b::scalar::dequant_f16_row;
using ::e2b::scalar::dot_f16_f32;
using ::e2b::scalar::dot_f32_f32;

using ::minicpm5::scalar::BlockQ4K;
using ::minicpm5::scalar::BlockQ6K;
using ::minicpm5::scalar::kQ4KBlockElems;
using ::minicpm5::scalar::kQ4KBlockBytes;
using ::minicpm5::scalar::kQ6KBlockElems;
using ::minicpm5::scalar::kQ6KBlockBytes;
using ::minicpm5::scalar::get_scale_min_k4;
using ::minicpm5::scalar::dequant_q4_k_block;
using ::minicpm5::scalar::dequant_q4_k_row;
using ::minicpm5::scalar::dot_q4_k_f32;

constexpr size_t kQ40BlockElems = 32;
constexpr size_t kQ40BlockBytes = 18;

}  // namespace lfm3::scalar
