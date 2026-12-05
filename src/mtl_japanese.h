#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tts_cpp::chatterbox::detail {

// Japanese kanji -> hiragana, for the multilingual tokenizer.
//
// The reference rewrites Japanese text with pykakasi before tokenizing:
// words written with kanji become their hiragana reading, everything else
// stays.  pykakasi's dictionary is GPL, so this reader gets the readings
// from IPAdic instead (NAIST/ICOT terms, see scripts/build-ja-dict.py) with
// the lattice search MeCab runs on it: every way to cut the sentence into
// dictionary words and unknown runs, the cheapest path by word and
// connection costs.  The readings are therefore not pykakasi's word for
// word; both are hiragana readings, which is what the model was trained on.
class ja_reader {
public:
    // Loads a dictionary written by scripts/build-ja-dict.py.  On failure
    // returns false and says why in `error`.
    bool load(const std::string & path, std::string & error);

    // `text` with each word that holds a kanji replaced by its reading in
    // hiragana; the rest is copied byte for byte.  As in the reference, a
    // reading that starts with HA or HE gets a space before it (it tells
    // the syllable from the particles written the same way).  A kanji no
    // dictionary word covers and that has no reading of its own is left
    // as it is.
    std::string to_kana(const std::string & text) const;

private:
    uint32_t m_n_ids = 0;
    std::vector<int16_t>  m_matrix;
    std::vector<uint32_t> m_surface_offset;
    std::vector<uint32_t> m_first_entry;
    std::vector<uint16_t> m_left_id;
    std::vector<uint16_t> m_right_id;
    std::vector<int16_t>  m_cost;
    std::vector<uint32_t> m_reading_offset;
    std::string           m_surfaces;
    std::string           m_readings;

    struct category { uint8_t invoke, group, length, pad; };
    struct range    { uint32_t lo, hi, mask, def; };
    struct unknown  { uint16_t cat, left_id, right_id; int16_t cost; };
    std::vector<category> m_categories;
    std::vector<range>    m_ranges;
    std::vector<unknown>  m_unknown;
    uint32_t              m_max_surface_bytes = 0;

    void char_info(uint32_t cp, uint32_t & mask, uint32_t & def) const;
    // Index of the surface equal to [s, s + len), or -1; `has_longer` says
    // whether some surface starts with these bytes and is longer.
    int64_t find_surface(const char * s, size_t len, bool & has_longer) const;
    const char * single_kanji_reading(const char * s, size_t len) const;
};

} // namespace tts_cpp::chatterbox::detail
