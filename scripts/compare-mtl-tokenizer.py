#!/usr/bin/env python3
"""Write the golden file of build/test-mtl-tokenizer: token ids of the
reference's own MTLTokenizer for sentences and random strings in the
languages the C++ tokenizer handles.

    python3 scripts/compare-mtl-tokenizer.py \\
        --upstream path/to/chatterbox/src/chatterbox/models/tokenizers/tokenizer.py \\
        --tokenizer-json grapheme_mtl_merged_expanded_v1.json \\
        --cangjie-json Cangjie5_TC.json --out golden.json
    build/test-mtl-tokenizer grapheme_mtl_merged_expanded_v1.json golden.json

Needs `tokenizers`; for Chinese `spacy-pkuseg`, for Japanese `pykakasi`
(without them the matching cases are left out and the script says so).
The reference's tokenizer.py is loaded from its file with torch and the Hub
stubbed: neither is needed to tokenize.

Chinese is checked twice, because the C++ side has no word segmenter:
- as the reference tokenizes when pkuseg is absent (no spaces added);
- on text cut by pkuseg beforehand, where the C++ side must give the
  reference's tokens with pkuseg (this script checks that both references
  agree on it).
Japanese is checked on text without kanji, the only kind the C++ accepts
(a few symbols become kanji under NFKD and are left out too), and without
the kana iteration marks (U+309D, U+309E, U+30FD, U+30FE): pykakasi repeats
what precedes them, the C++ side passes them through.
"""
import argparse
import importlib.util
import json
import random
import sys
import types
import unicodedata
from pathlib import Path

SENTENCES = {
    "en": ["Hello from ggml.", "He said “goodbye”—then left, at 5 o'clock."],
    "fr": ["Bonjour, ceci est un essai de la voix en français. Où est le cœur ?"],
    "de": ["Schöne Grüße aus der Straße, Äpfel und Öl."],
    "es": ["¿Dónde está el niño? ¡Aquí!"],
    "pl": ["Zażółć gęślą jaźń."],
    "tr": ["İstanbul'da çok güzel bir gün, değil mi?"],
    "el": ["Καλημέρα, τι κάνεις σήμερα;"],
    "ar": ["مرحبا، كيف حالك اليوم؟"],
    "ko": ["안녕하세요, 오늘 날씨가 좋네요."],
    "hi": [
        "नमस्ते, आज मौसम बहुत अच्छा है।",
        "मुझे क़िताबें पढ़ना पसंद है, ख़ासकर 2 बजे।",
    ],
    "zh": [
        "你好，今天天气很好。我们去公园散步吧。",
        "我有 3 本书和一台 Mac 电脑！",
        "繁體中文也要能讀：這是一個測試。",
    ],
    "ja": [
        "こんにちは、きょうはいいてんきですね。",
        "コンピューターで テストを します。ガギグゲゴ、ぱぴぷぺぽ！",
        "ﾊﾝｶｸｶﾅ も だいじょうぶ？ 123 abc",
    ],
}

# Codepoint ranges the random strings draw from, per language.
FUZZ = {
    "hi": [(0x0900, 0x097F), (0x20, 0x7E)],
    "zh": [(0x4E00, 0x9FFF)] * 6 + [(0x3400, 0x4DBF), (0xF900, 0xFAFF), (0x2F00, 0x2FD5),
                                   (0x3000, 0x303F), (0xFF00, 0xFF5E), (0x20000, 0x2A6DF),
                                   (0x2F800, 0x2FA1D), (0x20, 0x7E)],
    "ja": [(0x3041, 0x3096)] * 4 + [(0x30A1, 0x30FA)] * 3 + [(0x3000, 0x303F), (0xFF61, 0xFF9F),
                                                             (0x30FB, 0x30FF), (0x20, 0x7E)],
}


def load_reference(upstream: Path, tokenizer_json: Path, cangjie_json: Path):
    torch = types.ModuleType("torch")
    torch.Tensor = type("Tensor", (), {})
    torch.IntTensor = list
    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = lambda repo_id, filename, cache_dir=None: str(cangjie_json)
    sys.modules["torch"] = torch
    sys.modules["huggingface_hub"] = hub
    spec = importlib.util.spec_from_file_location("upstream_tokenizer", upstream)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, module.MTLTokenizer(str(tokenizer_json))


def random_text(rng: random.Random, ranges, length: int) -> str:
    out = []
    while len(out) < length:
        lo, hi = rng.choice(ranges)
        ch = chr(rng.randint(lo, hi))
        # Unassigned and private codepoints say nothing about a real text.
        if unicodedata.category(ch) in ("Cn", "Co", "Cs", "Cc"):
            continue
        out.append(ch)
    return "".join(out).strip() or "a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", type=Path, required=True)
    ap.add_argument("--tokenizer-json", type=Path, required=True)
    ap.add_argument("--cangjie-json", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fuzz", type=int, default=300, help="random strings per language")
    args = ap.parse_args()

    module, tok = load_reference(args.upstream, args.tokenizer_json, args.cangjie_json)
    segmenter = tok.cangjie_converter.segmenter
    try:
        import pykakasi  # noqa: F401
        have_kakasi = True
    except ImportError:
        have_kakasi = False
        print("pykakasi missing: Japanese cases left out")
    if segmenter is None:
        print("spacy-pkuseg missing: pre-segmented Chinese cases left out")

    rng = random.Random(20261205)
    texts = {lang: list(v) for lang, v in SENTENCES.items()}
    for lang, ranges in FUZZ.items():
        for _ in range(args.fuzz):
            texts[lang].append(random_text(rng, ranges, rng.randint(1, 40)))

    cases = []

    def add(lang, text):
        cases.append({"lang": lang, "text": text, "ids": tok.encode(text, language_id=lang)})

    for lang, items in texts.items():
        for text in items:
            if lang == "ja":
                norm = tok.preprocess_text(text)
                skipped = any(module.is_kanji(c) or c in "\u309d\u309e\u30fd\u30fe" for c in norm)
                if have_kakasi and not skipped:
                    add(lang, text)
            elif lang == "zh":
                with_pkuseg = tok.encode(text, language_id=lang) if segmenter else None
                tok.cangjie_converter.segmenter = None
                add(lang, text)
                if segmenter:
                    cut = " ".join(segmenter.cut(tok.preprocess_text(text)))
                    add(lang, cut)
                    if cases[-1]["ids"] != with_pkuseg:
                        sys.exit(f"pre-segmented text does not give the reference's tokens: {text!r}")
                tok.cangjie_converter.segmenter = segmenter
            else:
                add(lang, text)

    args.out.write_text(json.dumps({"cases": cases}, ensure_ascii=False), encoding="utf-8")
    per = {}
    for c in cases:
        per[c["lang"]] = per.get(c["lang"], 0) + 1
    print(f"Wrote {args.out}: {len(cases)} cases", per)


if __name__ == "__main__":
    main()
