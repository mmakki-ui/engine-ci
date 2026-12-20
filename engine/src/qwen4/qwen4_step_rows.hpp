// qwen4_step_rows.hpp - unit L7 GRAPH-WAITS (plan desk/qwen4/plan/rulings/PLAN-BENCH-16dec.md unit L7). ASD-STE100. Host header, C++17, no card type.
// The host half of the out rows of one trunk pass. CardDev::trunk_pass (qwen4_family_step.cu) enqueues the device work and holds NO host wait: the card token and the finite flags of each row are copied
// to pinned host memory, and CardDev::step_finish waits ONCE, after the family step, and then calls step_rows_pick. The rule is the rule of the loop that stood in CardDev::trunk_pass at a36df5a4:293-309
// (tests/one/e2/stepgraph.sh case "rows" runs both and compares): an out row is a CARD row when the row asked for a card token (want == token_want) and all n_blocks flags of the row are 0.
// A card row gets its token and finite = 1. Any other out row gets a host logits row (tok stays -1): the pair (k, i) goes to host_rows, k = the out row, i = the row of the batch.
#pragma once

#include <cstdint>
#include <vector>

namespace qwen4 {

struct HostRow {
    int k = 0;   // the out row
    int i = 0;   // the row of the batch
};

// row_want: one value for each row of the batch (0 = no out row). tok_h: [n] card tokens. flag_h: [n, n_blocks] flags (0 = all values of the slice are finite).
// res_tok, res_finite: [n_out] (res_tok may be NULL when no row asked for a card token). host_rows is cleared and filled.
inline void step_rows_pick(const std::vector<int>& row_want, int token_want, int n_blocks, const int32_t* tok_h, const uint32_t* flag_h, int32_t* res_tok, uint8_t* res_finite,
                           std::vector<HostRow>* host_rows) {
    host_rows->clear();
    int k = 0;
    for (size_t i = 0; i < row_want.size(); ++i) {
        if (row_want[i] == 0) continue;
        bool card = false;
        if (row_want[i] == token_want) {
            card = true;
            for (int b = 0; b < n_blocks; ++b) card = card && flag_h[i * (size_t) n_blocks + (size_t) b] == 0u;
        }
        if (card) {
            res_tok[(size_t) k] = tok_h[i];
            res_finite[(size_t) k] = 1;
        } else {
            host_rows->push_back(HostRow{k, (int) i});
        }
        ++k;
    }
}

}  // namespace qwen4
