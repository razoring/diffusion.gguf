#include "spec/suffix_automaton.h"

#include <algorithm>

namespace diffusion {

SuffixAutomaton::SuffixAutomaton() {
    clear();
}

void SuffixAutomaton::clear() {
    tokens_.clear();
    states_.clear();
    extra_edges_.clear();
    states_.push_back(State{});
    last_state_ = 0;
}

void SuffixAutomaton::reserve(size_t expected_tokens) {
    tokens_.reserve(expected_tokens);
    states_.reserve(expected_tokens * 2 + 1);
}

int SuffixAutomaton::find_edge(int state, int32_t tok) const {
    const State & s = states_[static_cast<size_t>(state)];
    for (uint8_t i = 0; i < s.n_inline; ++i) {
        if (s.inline_tr[i].tok == tok) {
            return s.inline_tr[i].next;
        }
    }
    if (s.extra_idx >= 0) {
        const auto & vec = extra_edges_[static_cast<size_t>(s.extra_idx)];
        for (const auto & tr : vec) {
            if (tr.tok == tok) {
                return tr.next;
            }
        }
    }
    return -1;
}

void SuffixAutomaton::set_edge(int state, int32_t tok, int next) {
    State & s = states_[static_cast<size_t>(state)];
    for (uint8_t i = 0; i < s.n_inline; ++i) {
        if (s.inline_tr[i].tok == tok) {
            s.inline_tr[i].next = next;
            return;
        }
    }
    if (s.extra_idx >= 0) {
        auto & vec = extra_edges_[static_cast<size_t>(s.extra_idx)];
        for (auto & tr : vec) {
            if (tr.tok == tok) {
                tr.next = next;
                return;
            }
        }
        vec.push_back(Transition{tok, next});
        return;
    }
    if (s.n_inline < 2) {
        s.inline_tr[s.n_inline++] = Transition{tok, next};
        return;
    }
    s.extra_idx = static_cast<int32_t>(extra_edges_.size());
    extra_edges_.push_back({ Transition{tok, next} });
}

void SuffixAutomaton::clone_edges(int src, int dst) {
    const State & s = states_[static_cast<size_t>(src)];
    states_[static_cast<size_t>(dst)].n_inline     = s.n_inline;
    states_[static_cast<size_t>(dst)].inline_tr[0] = s.inline_tr[0];
    states_[static_cast<size_t>(dst)].inline_tr[1] = s.inline_tr[1];
    if (s.extra_idx >= 0) {
        const std::vector<Transition> copy_vec = extra_edges_[static_cast<size_t>(s.extra_idx)];
        const int32_t new_extra = static_cast<int32_t>(extra_edges_.size());
        extra_edges_.push_back(copy_vec);
        states_[static_cast<size_t>(dst)].extra_idx = new_extra;
    } else {
        states_[static_cast<size_t>(dst)].extra_idx = -1;
    }
}

void SuffixAutomaton::append(int32_t tok) {
    const int32_t pos = static_cast<int32_t>(tokens_.size());
    tokens_.push_back(tok);

    const int cur = static_cast<int>(states_.size());
    states_.push_back(State{});
    states_[cur].len      = states_[last_state_].len + 1;
    states_[cur].last_pos = pos;
    states_[cur].prev_pos = -1;
    states_[cur].occ      = 1;

    int p = last_state_;
    while (p != -1 && find_edge(p, tok) < 0) {
        set_edge(p, tok, cur);
        p = states_[p].link;
    }
    if (p == -1) {
        states_[cur].link = 0;
    } else {
        const int q = find_edge(p, tok);
        if (states_[p].len + 1 == states_[q].len) {
            states_[cur].link = q;
        } else {
            const int clone = static_cast<int>(states_.size());
            states_.push_back(State{});
            states_[clone].len      = states_[p].len + 1;
            states_[clone].link     = states_[q].link;
            states_[clone].last_pos = states_[q].last_pos;
            states_[clone].prev_pos = states_[q].prev_pos;
            states_[clone].occ      = states_[q].occ;
            clone_edges(q, clone);

            while (p != -1 && find_edge(p, tok) == q) {
                set_edge(p, tok, clone);
                p = states_[p].link;
            }
            states_[q].link   = clone;
            states_[cur].link = clone;
        }
    }
    last_state_ = cur;

    // Update recency & count along suffix links (bounded hops keeps O(1) worst-case)
    int up = states_[cur].link;
    for (int hops = 0; up > 0 && hops < 16; ++hops) {
        State & st = states_[up];
        if (st.last_pos != pos) {
            st.prev_pos = st.last_pos;
            st.last_pos = pos;
            st.occ++;
        }
        up = st.link;
    }
}

void SuffixAutomaton::append_batch(const int32_t * toks, size_t n) {
    if (!toks || n == 0) return;
    reserve(tokens_.size() + n);
    for (size_t i = 0; i < n; ++i) {
        append(toks[i]);
    }
}

bool SuffixAutomaton::propose(
        const int32_t * prefix,
        size_t          prefix_len,
        int             max_draft,
        int             min_match_len,
        std::vector<int32_t> & out_tokens,
        int           & out_match_len,
        int           & out_occ) const {
    out_tokens.clear();
    out_match_len = 0;
    out_occ = 0;
    if (!prefix || prefix_len == 0 || max_draft <= 0 || tokens_.size() < 2) {
        return false;
    }

    const size_t window = std::min<size_t>(prefix_len, 48);
    const size_t start  = prefix_len - window;
    int state = 0;
    int len   = 0;
    for (size_t i = start; i < prefix_len; ++i) {
        const int32_t tok = prefix[i];
        int nxt = find_edge(state, tok);
        while (state > 0 && nxt < 0) {
            state = states_[state].link;
            len   = states_[state].len;
            nxt   = find_edge(state, tok);
        }
        if (nxt >= 0) {
            state = nxt;
            len   = std::min(len + 1, states_[state].len);
        } else {
            state = 0;
            len   = 0;
        }
    }

    const int32_t total_len = static_cast<int32_t>(tokens_.size());
    int cur = state;
    int cur_len = len;
    while (cur > 0 && cur_len >= min_match_len) {
        const State & st = states_[cur];
        int32_t match_pos = (st.last_pos >= 0 && st.last_pos + 1 < total_len) ? st.last_pos : st.prev_pos;
        if (match_pos >= 0 && match_pos + 1 < total_len) {
            out_match_len = cur_len;
            out_occ       = std::max(1, st.occ);
            const int take = std::min(max_draft, total_len - 1 - match_pos);
            out_tokens.reserve(static_cast<size_t>(take));
            for (int k = 1; k <= take; ++k) {
                out_tokens.push_back(tokens_[static_cast<size_t>(match_pos + k)]);
            }
            return !out_tokens.empty();
        }
        cur = st.link;
        if (cur > 0) {
            cur_len = std::min(cur_len, states_[cur].len);
        }
    }
    return false;
}

} // namespace diffusion
