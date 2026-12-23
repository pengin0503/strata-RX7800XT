#pragma once

#include "../glimmer_history_proposal.hpp"
#include <cassert>

inline void test_history_proposal() {
  using strata::glimmer::HistoryProposal;
  std::vector<int32_t> prompt;
  for (int i = 1; i <= 40; ++i) prompt.push_back(i);
  prompt.insert(prompt.end(), {99, 1, 2, 3, 4, 5, 6, 7});
  std::vector<int32_t> block;
  HistoryProposal off(false, prompt, 8);
  assert(!off.propose(16, block));
  HistoryProposal edit(true, prompt, 8);
  assert(!edit.propose(0, block));
  assert(!edit.propose(17, block));
  assert(edit.propose(16, block));
  assert(block.size() == 16 && block[0] == 8 && block[15] == 23);
  auto target = block;
  for (int i = 0; i < 16; ++i) target[i] = 9 + i;
  target[2] = 111;
  assert(edit.commit(block, target) == 3);
  assert(!edit.propose(16, block)); // rejected suffix never enters the index
  assert(edit.copy_rounds() == 1);
  HistoryProposal periodic(true, {1,2,3,1,2,3,1,2,3,1,2}, 3);
  assert(periodic.propose(8, block));
  assert((block == std::vector<int32_t>{3,1,2,3,1,2,3,1}));
  assert(periodic.commit(block, std::array<int32_t,8>{1,2,3,1,2,3,1,2}) == 8);
  assert(periodic.propose(16, block));
  assert(block.front() == 2 && block.back() == 2);
  // A perfect neural prediction followed by only eight matching tokens
  // should not be displaced by a short, potentially ambiguous match.
  HistoryProposal fast(true, prompt, 101);
  assert(!fast.propose(16, block));
  const std::array<int32_t,16> neural{101,102,103,104,105,106,107,108,109,1,2,3,4,5,6,7};
  const std::array<int32_t,16> full{102,103,104,105,106,107,108,109,1,2,3,4,5,6,7,8};
  assert(fast.commit(std::array<int32_t,2>{101,0}, std::array<int32_t,2>{101,0}) == 1);
  assert(fast.commit(neural, full) == 16);
  assert(!fast.propose(16, block));
  assert(fast.propose(8, block));
  assert(fast.commit({}, {}) == 0);
  // The first full round can be the unchanged prefix before an edit.
  HistoryProposal prefix(true, prompt, 1);
  std::array<int32_t,16> src{}, dst{};
  for (int i = 0; i < 16; ++i) { src[i] = i + 1; dst[i] = i + 2; }
  assert(prefix.commit(src, dst) == 16);
  assert(!prefix.propose(16, block));
  for (int i = 0; i < 16; ++i) { src[i] += 16; dst[i] += 16; }
  assert(prefix.commit(src, dst) == 16);
  // The continuation must exist beyond the second neural block.
  assert(prefix.propose(8, block));
  assert(block[1] == 34);
  HistoryProposal weak(true, {1,2,3,4,5,6,7,1,2}, 3);
  assert(!weak.propose(8, block));
  assert(weak.commit(std::array<int32_t,3>{3,4,5}, std::array<int32_t,3>{6,5,7}) == 1);
  assert(weak.copy_rounds() == 0);
}
