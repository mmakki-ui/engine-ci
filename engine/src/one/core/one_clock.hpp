// core/one_clock.hpp - one/core: the clock of the serve loop. ASD-STE100. Lifted from core/one_serve_slots.hpp with no change (HOST-I): the park store needs it.
#ifndef STRATA_ONE_CLOCK_HPP
#define STRATA_ONE_CLOCK_HPP

#include <chrono>

namespace strata {
namespace one {
namespace serve {

/* The clock of the slot rows: seconds, monotonic. t_start of a request is read from it (the scheduler takes the oldest request first). */
inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace serve
}  // namespace one
}  // namespace strata

#endif  // STRATA_ONE_CLOCK_HPP
