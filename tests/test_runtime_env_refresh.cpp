#include "strata/core/ckpt_cow.hpp"
#include "strata/core/mtp_slim.hpp"
#include "strata/prefill/ple_batch_cap.hpp"

#include <cassert>
#include <cstdlib>

int main() {
    unsetenv("STRATA_CKPT_COW");
    unsetenv("STRATA_MTP_SLIM");
    unsetenv("STRATA_PLE_BATCH_CAP");
    assert(!strata::core::ckpt_cow_enabled());
    assert(!strata::core::mtp_slim_enabled());
    assert(strata::prefill::ple_batch_cap() == 0);
    setenv("STRATA_CKPT_COW", "1", 1);
    setenv("STRATA_MTP_SLIM", "1", 1);
    setenv("STRATA_PLE_BATCH_CAP", "64", 1);
    assert(strata::core::ckpt_cow_enabled());
    assert(strata::core::mtp_slim_enabled());
    assert(strata::prefill::ple_batch_cap() == 64);
    setenv("STRATA_PLE_BATCH_CAP", "128", 1);
    assert(strata::prefill::ple_batch_cap() == 128);
    setenv("STRATA_CKPT_COW", "0", 1);
    setenv("STRATA_MTP_SLIM", "0", 1);
    unsetenv("STRATA_PLE_BATCH_CAP");
    assert(!strata::core::ckpt_cow_enabled());
    assert(!strata::core::mtp_slim_enabled());
    assert(strata::prefill::ple_batch_cap() == 0);
}
