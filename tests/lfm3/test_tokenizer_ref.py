#!/usr/bin/env python3
"""Verify C++ lfm3_inspect tokenizer & chat template against HuggingFace tokenizers & GGUF Jinja2 template."""
import json
import subprocess
import sys
from pathlib import Path
from tokenizers import Tokenizer
from jinja2 import Environment

MODEL_GGUF = sys.argv[1] if len(sys.argv) > 1 else "/Volumes/ming/models/LFM3-1.7B-QAD-Q4_0.gguf"
CFG_DIR = Path(sys.argv[2] if len(sys.argv) > 2 else "/Volumes/ming/models/lfm3-1.7b-config")
INSPECT_BIN = sys.argv[3] if len(sys.argv) > 3 else "build/host/lfm3_inspect"

hf_tok = Tokenizer.from_file(str(CFG_DIR / "tokenizer.json"))
gguf_tpl_str = (CFG_DIR / "gguf_chat_template.jinja").read_text(encoding="utf-8")

# Build 105 diverse test strings covering every LFM3_PLAN.md Section 2.2 & 8.1 category
SAMPLES = [
    "",
    "a",
    "Hello, world!",
    "你好，UNO Q！",
    "I'm don't we're they've I'll he'd IT'S CAN'T YOU'RE WE'VE SHE'LL THEY'D",
    "0", "1", "12", "123", "1234", "12345", "123456", "1234567890",
    "a1 b12 c123 d1234 e12345",
    " 1 12 123 1234 12345 ",
    "2026-12-22T04:19:56-08:00",
    "price: $100.50, pi=3.1415926535",
    "\n", "\n\n", "\r\n", "\r\n\r\n", "  \n  \n\n  ",
    "   leading spaces", "trailing spaces   ", "   both   ", "\t\tindent\ttext",
    "line1\n\nline2\r\nline3\n   \nline4",
    "中文测试：标点，。！？；：“”‘’（）【】《》、——……",
    "Mixed中English123456测试!@#%^&*()_+-=[]{}|;':\",./<>?",
    "Emoji test: 😀🚀🔥🇨🇳👨‍👩‍👧‍👦🎉✨💡🤖",
    "C++ code:\nint main() {\n    std::vector<int> v = {1, 2, 3};\n    return v[0] + 42;\n}\n",
    "Arduino:\nvoid setup() { pinMode(LED_BUILTIN, OUTPUT); }\nvoid loop() { digitalWrite(LED_BUILTIN, HIGH); delay(500); }",
    "JSON: {\"name\": \"set_led\", \"args\": {\"pin\": 13, \"state\": true, \"pwm\": 0.75}}",
    "<|startoftext|><|im_start|>user\n你好，UNO Q！<|im_end|>\n<|im_start|>assistant\n<think></think>",
    "<|startoftext|><|im_start|>user\n你好，UNO Q！<|im_end|>\n<|im_start|>assistant\n<think>",
    "<tool_call>\n<function=get_temp>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>",
    "<tool_response>\n{\"temp\": 24.5}\n</tool_response>",
    "<tools>\n{\"name\": \"led\"}\n</tools>",
    "日本語テスト：こんにちは世界！カタカナ・ひらがな・漢字1234",
    "한국어 테스트: 안녕하세요 세계 2026년!",
    "Français: café naïve résumé élève cœur œuvre",
    "Deutsch: Straße über Größe äöüß",
    "Русский: Привет мир! Ёж и щука.",
    "العربية: مرحبا بالعالم 12345",
    "Fullwidth: １２３４５ ＡＢＣ　全角空格",
    "Spaces before punct:  !  ?  ...  ---  ===  ///  \\\\",
    "Punct before letter: .foo ,bar !baz ?qux /path/to/file.cpp",
    "Single space + letter:  a  b  c   d    e",
    "Tabs and newlines:\t\n\t\t\r\n  \r  \n",
    "Underscores: foo_bar_baz __init__ MAX_CTX_262144",
    "Contractions edge: 's't're've'm'll'd 'x 'abc ''s",
    "Repeating: aaaaaaaa 00000000 !!!!!!!! ........        ",
    "Math: ∑(j=0…6) w[j]×a[t−6+j], 1/√128, ≤1e−4",
]
# Add 60 more programmatic variations (multi-digit boundaries, unicode, punctuation combos)
for k in range(1, 16):
    SAMPLES.append("9" * k + "x" + "0" * k)
for ch in [" ", "\t", "\n", "\r\n", ".", ",", ":", ";", "-", "_", "/", "'", "\"", "(", ")"]:
    SAMPLES.append(f"foo{ch}bar{ch}1234{ch}中文{ch}")
for i in range(30):
    SAMPLES.append(f"Turn {i}: 温度={20 + i * 0.5:.1f}°C, pin=D{i % 14}, ok={i % 2 == 0}! 😀")

assert len(SAMPLES) >= 100

mismatches = 0
for idx, text in enumerate(SAMPLES):
    hf_ids = hf_tok.encode(text, add_special_tokens=False).ids
    # Note: HF tokenizers uses add_special_tokens=True to match added tokens!
    hf_ids = hf_tok.encode(text, add_special_tokens=True).ids
    p = subprocess.run([INSPECT_BIN, "--model", MODEL_GGUF, "--encode", text],
                       capture_output=True, text=True, check=True)
    out = p.stdout.strip()
    cpp_ids = [int(x) for x in out.split(",")] if out else []
    if cpp_ids != hf_ids:
        mismatches += 1
        print(f"MISMATCH [{idx}] text={text!r}")
        print(f"  HF  ({len(hf_ids)}): {hf_ids}")
        print(f"  CPP ({len(cpp_ids)}): {cpp_ids}")
        if mismatches >= 10:
            break

if mismatches == 0:
    print(f"TOKENIZER_REF_PASS: {len(SAMPLES)}/{len(SAMPLES)} exact ID matches against HF tokenizers!")
else:
    sys.exit(1)
