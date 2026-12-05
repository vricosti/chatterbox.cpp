#include "mtl_japanese.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>

namespace tts_cpp::chatterbox::detail {

namespace {

const uint32_t k_no_reading = 0xFFFFFFFFu;
// char.def's second category: whitespace, skipped between words.
const uint32_t k_space_category = 1;
// MeCab's default for the longest run taken as one unknown word.
const size_t k_max_grouping = 24;

bool is_kanji(uint32_t cp) { return cp >= 0x4E00 && cp <= 0x9FFF; }

// Decodes one UTF-8 character; a malformed byte counts as one character.
size_t utf8_next(const std::string & s, size_t pos, uint32_t & cp) {
    const uint8_t b0 = (uint8_t) s[pos];
    size_t extra = 0;
    if (b0 < 0x80)                { cp = b0;        return 1; }
    else if ((b0 & 0xE0) == 0xC0) { cp = b0 & 0x1F; extra = 1; }
    else if ((b0 & 0xF0) == 0xE0) { cp = b0 & 0x0F; extra = 2; }
    else if ((b0 & 0xF8) == 0xF0) { cp = b0 & 0x07; extra = 3; }
    else                          { cp = 0xFFFD;    return 1; }
    if (pos + extra >= s.size())  { cp = 0xFFFD;    return 1; }
    for (size_t i = 1; i <= extra; ++i) {
        const uint8_t b = (uint8_t) s[pos + i];
        if ((b & 0xC0) != 0x80)   { cp = 0xFFFD;    return 1; }
        cp = (cp << 6) | (b & 0x3F);
    }
    return 1 + extra;
}

template <typename T>
bool take(const std::string & blob, size_t & pos, size_t count, std::vector<T> & out) {
    const size_t bytes = count * sizeof(T);
    if (bytes / sizeof(T) != count || pos > blob.size() || bytes > blob.size() - pos) return false;
    out.resize(count);
    if (bytes) std::memcpy(out.data(), blob.data() + pos, bytes);
    pos += bytes;
    return true;
}

} // namespace

// The file is little-endian and read as is: every platform this project
// builds for is little-endian.
bool ja_reader::load(const std::string & path, std::string & error) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { error = "cannot open " + path; return false; }
    std::string blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    const auto bad = [&](const char * why) {
        error = path + ": " + why;
        *this = ja_reader();
        return false;
    };
    if (blob.size() < 8 + 8 * sizeof(uint32_t) || std::memcmp(blob.data(), "CBJADIC1", 8) != 0) {
        return bad("not a chatterbox Japanese dictionary");
    }
    size_t pos = 8;
    std::vector<uint32_t> h;
    take(blob, pos, 8, h);
    const uint32_t n_ids = h[0], n_surfaces = h[1], n_entries = h[2], surface_bytes = h[3],
                   reading_bytes = h[4], n_categories = h[5], n_ranges = h[6], n_unknown = h[7];
    if (n_ids == 0 || n_ids > 0xFFFF || n_categories < 2 || n_categories > 32) return bad("bad header");

    m_n_ids = n_ids;
    bool ok = take(blob, pos, (size_t) n_ids * n_ids, m_matrix)
           && take(blob, pos, (size_t) n_surfaces + 1, m_surface_offset)
           && take(blob, pos, (size_t) n_surfaces + 1, m_first_entry)
           && take(blob, pos, n_entries, m_left_id)
           && take(blob, pos, n_entries, m_right_id)
           && take(blob, pos, n_entries, m_cost)
           && take(blob, pos, n_entries, m_reading_offset);
    if (!ok || pos > blob.size() || (size_t) surface_bytes + reading_bytes > blob.size() - pos) {
        return bad("truncated");
    }
    m_surfaces.assign(blob, pos, surface_bytes);
    pos += surface_bytes;
    m_readings.assign(blob, pos, reading_bytes);
    pos += reading_bytes;
    static_assert(sizeof(category) == 4 && sizeof(range) == 16 && sizeof(unknown) == 8,
                  "the dictionary's records are read by memcpy");
    ok = take(blob, pos, n_categories, m_categories)
      && take(blob, pos, n_ranges, m_ranges)
      && take(blob, pos, n_unknown, m_unknown);
    if (!ok || pos != blob.size()) return bad("truncated");

    // Everything the search indexes with is checked once here.
    m_max_surface_bytes = 0;
    for (uint32_t i = 0; i < n_surfaces; ++i) {
        if (m_surface_offset[i] > m_surface_offset[i + 1] || m_first_entry[i] > m_first_entry[i + 1]) {
            return bad("bad index");
        }
        m_max_surface_bytes = std::max(m_max_surface_bytes, m_surface_offset[i + 1] - m_surface_offset[i]);
    }
    if (m_surface_offset[n_surfaces] != surface_bytes || m_first_entry[n_surfaces] != n_entries) {
        return bad("bad index");
    }
    if (!m_readings.empty() && m_readings.back() != '\0') return bad("bad readings");
    for (uint32_t i = 0; i < n_entries; ++i) {
        if (m_left_id[i] >= n_ids || m_right_id[i] >= n_ids) return bad("bad connection id");
        if (m_reading_offset[i] != k_no_reading && m_reading_offset[i] >= reading_bytes) return bad("bad reading");
    }
    for (const auto & r : m_ranges) {
        if (r.def >= n_categories || r.lo > r.hi) return bad("bad character range");
    }
    for (const auto & u : m_unknown) {
        if (u.cat >= n_categories || u.left_id >= n_ids || u.right_id >= n_ids) return bad("bad unknown-word entry");
    }
    return true;
}

void ja_reader::char_info(uint32_t cp, uint32_t & mask, uint32_t & def) const {
    size_t lo = 0, hi = m_ranges.size();
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (m_ranges[mid].hi < cp) lo = mid + 1;
        else                       hi = mid;
    }
    if (lo < m_ranges.size() && m_ranges[lo].lo <= cp) {
        mask = m_ranges[lo].mask;
        def  = m_ranges[lo].def;
    } else {
        mask = 1;
        def  = 0;
    }
}

int64_t ja_reader::find_surface(const char * s, size_t len, bool & has_longer) const {
    const size_t n = m_surface_offset.size() - 1;
    // First surface that is not below [s, s + len) in byte order.
    size_t lo = 0, hi = n;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        const char * m = m_surfaces.data() + m_surface_offset[mid];
        const size_t mlen = m_surface_offset[mid + 1] - m_surface_offset[mid];
        const int c = std::memcmp(m, s, std::min(mlen, len));
        if (c < 0 || (c == 0 && mlen < len)) lo = mid + 1;
        else                                 hi = mid;
    }
    const auto starts_with = [&](size_t i) {
        const size_t ilen = m_surface_offset[i + 1] - m_surface_offset[i];
        return ilen >= len && std::memcmp(m_surfaces.data() + m_surface_offset[i], s, len) == 0;
    };
    has_longer = false;
    if (lo >= n || !starts_with(lo)) return -1;
    const bool exact = m_surface_offset[lo + 1] - m_surface_offset[lo] == len;
    // Surfaces are unique, so a longer one with this prefix is the next one
    // when this one is the prefix itself.
    has_longer = exact ? (lo + 1 < n && starts_with(lo + 1)) : true;
    return exact ? (int64_t) lo : -1;
}

const char * ja_reader::single_kanji_reading(const char * s, size_t len) const {
    bool has_longer = false;
    const int64_t i = find_surface(s, len, has_longer);
    if (i < 0) return nullptr;
    // Entries of a surface are sorted by cost: the first reading is the
    // most common one.
    for (uint32_t e = m_first_entry[i]; e < m_first_entry[i + 1]; ++e) {
        if (m_reading_offset[e] != k_no_reading) return m_readings.data() + m_reading_offset[e];
    }
    return nullptr;
}

std::string ja_reader::to_kana(const std::string & text) const {
    if (m_n_ids == 0 || text.empty()) return text;

    // Characters: codepoint, byte offset, categories.
    std::vector<uint32_t> cps, off, mask, def;
    for (size_t pos = 0; pos < text.size();) {
        uint32_t cp = 0;
        const size_t len = utf8_next(text, pos, cp);
        uint32_t m = 0, d = 0;
        char_info(cp, m, d);
        cps.push_back(cp);
        off.push_back((uint32_t) pos);
        mask.push_back(m);
        def.push_back(d);
        pos += len;
    }
    off.push_back((uint32_t) text.size());

    // Trailing whitespace is outside the lattice.
    size_t n = cps.size();
    while (n > 0 && def[n - 1] == k_space_category) --n;
    if (n == 0) return text;

    struct node {
        uint32_t from;      // where the whitespace before the word starts
        uint32_t begin;     // first character of the word
        uint32_t end;
        uint16_t left_id, right_id;
        uint32_t reading;
        int64_t  best;
        int32_t  prev;
    };
    std::vector<node> nodes;
    std::vector<std::vector<int32_t>> ends_at(n + 1);
    nodes.push_back({0, 0, 0, 0, 0, k_no_reading, 0, -1});   // beginning of sentence
    ends_at[0].push_back(0);

    const auto connect = [&](uint32_t from, uint32_t begin, uint32_t end, uint16_t left_id,
                             uint16_t right_id, int16_t cost, uint32_t reading) {
        int64_t best = std::numeric_limits<int64_t>::max();
        int32_t prev = -1;
        for (int32_t p : ends_at[from]) {
            const int64_t c = nodes[p].best + m_matrix[(size_t) nodes[p].right_id * m_n_ids + left_id];
            if (c < best) { best = c; prev = p; }
        }
        nodes.push_back({from, begin, end, left_id, right_id, reading, best + cost, prev});
        ends_at[end].push_back((int32_t) nodes.size() - 1);
    };

    for (uint32_t from = 0; from < n; ++from) {
        if (ends_at[from].empty()) continue;
        uint32_t begin = from;
        while (def[begin] == k_space_category) ++begin;   // stops before n: no trailing whitespace

        // Dictionary words that start here.
        bool found = false;
        for (uint32_t end = begin + 1; end <= n; ++end) {
            const size_t len = off[end] - off[begin];
            if (len > m_max_surface_bytes) break;
            bool has_longer = false;
            const int64_t s = find_surface(text.data() + off[begin], len, has_longer);
            if (s >= 0) {
                for (uint32_t e = m_first_entry[s]; e < m_first_entry[s + 1]; ++e) {
                    connect(from, begin, end, m_left_id[e], m_right_id[e], m_cost[e], m_reading_offset[e]);
                }
                found = true;
            }
            if (!has_longer) break;
        }

        // Unknown words, by MeCab's rules for the character's category:
        // always when the category says so, else only without a dictionary
        // word; the whole run of like characters when it groups, and the
        // first 1..length characters.
        const category & cat = m_categories[def[begin]];
        if (cat.invoke || !found) {
            bool added = false;
            const auto add_unknown = [&](uint32_t end) {
                for (const auto & u : m_unknown) {
                    if (u.cat != def[begin]) continue;
                    connect(from, begin, end, u.left_id, u.right_id, u.cost, k_no_reading);
                    added = true;
                }
            };
            uint32_t run = begin + 1;
            while (run < n && (mask[run] & mask[begin]) != 0) ++run;
            uint32_t grouped = 0;
            if (cat.group) {
                if (run - begin <= k_max_grouping) add_unknown(run);
                grouped = run;
            }
            for (uint32_t i = 1; i <= cat.length && begin + i <= run; ++i) {
                if (begin + i != grouped) add_unknown(begin + i);
            }
            if (!added && !found) {
                // Nothing fits (a category without template): one character
                // as the default category, so the sentence stays connected.
                for (const auto & u : m_unknown) {
                    if (u.cat == 0) connect(from, begin, begin + 1, u.left_id, u.right_id, u.cost, k_no_reading);
                }
            }
        }
    }

    // End of sentence, then the best path backwards.
    int32_t last = -1;
    {
        int64_t best = std::numeric_limits<int64_t>::max();
        for (int32_t p : ends_at[n]) {
            const int64_t c = nodes[p].best + m_matrix[(size_t) nodes[p].right_id * m_n_ids];
            if (c < best) { best = c; last = p; }
        }
    }
    if (last < 0) return text;   // unreachable: every position yields a word
    std::vector<int32_t> path;
    for (int32_t i = last; i > 0; i = nodes[i].prev) path.push_back(i);
    std::reverse(path.begin(), path.end());

    std::string out;
    out.reserve(text.size() * 2);
    for (int32_t i : path) {
        const node & w = nodes[i];
        out.append(text, off[w.from], off[w.begin] - off[w.from]);
        bool kanji = false;
        for (uint32_t c = w.begin; c < w.end; ++c) kanji = kanji || is_kanji(cps[c]);
        if (!kanji) {
            out.append(text, off[w.begin], off[w.end] - off[w.begin]);
            continue;
        }
        std::string reading;
        if (w.reading != k_no_reading) {
            reading = m_readings.data() + w.reading;
        } else {
            // A word the dictionary does not have: each kanji by its own
            // most common reading, when it has one.
            for (uint32_t c = w.begin; c < w.end; ++c) {
                const char * s = text.data() + off[c];
                const size_t len = off[c + 1] - off[c];
                const char * r = is_kanji(cps[c]) ? single_kanji_reading(s, len) : nullptr;
                if (r) reading += r;
                else   reading.append(s, len);
            }
        }
        // U+306F HA, U+3078 HE.
        if (reading.compare(0, 3, "\xE3\x81\xAF") == 0 || reading.compare(0, 3, "\xE3\x81\xB8") == 0) {
            out.push_back(' ');
        }
        out += reading;
    }
    out.append(text, off[n], std::string::npos);
    return out;
}

} // namespace tts_cpp::chatterbox::detail
