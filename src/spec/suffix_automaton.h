#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace diffusion {

/**
 * O(N) online Suffix Automaton for Tier-0 exact context continuation matching.
 * Tracks both last_pos and prev_pos per state so queries at the active sequence
 * tail immediately resolve to the most recent completed prior occurrence.
 */
class SuffixAutomaton {
public:
    SuffixAutomaton();

    void clear();
    void reserve(size_t expected_tokens);

    void append(int32_t tok);
    void append_batch(const int32_t * toks, size_t n);

    bool propose(
        const int32_t * prefix,
        size_t          prefix_len,
        int             max_draft,
        int             min_match_len,
        std::vector<int32_t> & out_tokens,
        int           & out_match_len,
        int           & out_occ
    ) const;

    size_t size() const { return tokens_.size(); }

private:
    struct Transition {
        int32_t tok  = -1;
        int32_t next = -1;
    };

    struct State {
        int32_t len       = 0;
        int32_t link      = -1;
        int32_t last_pos  = -1;
        int32_t prev_pos  = -1;
        int32_t occ       = 0;
        Transition inline_tr[2];
        uint8_t n_inline  = 0;
        int32_t extra_idx = -1;
    };

    int  find_edge(int state, int32_t tok) const;
    void set_edge(int state, int32_t tok, int next);
    void clone_edges(int src, int dst);

    std::vector<int32_t>                 tokens_;
    std::vector<State>                   states_;
    std::vector<std::vector<Transition>> extra_edges_;
    int                                  last_state_ = 0;
};

} // namespace diffusion
