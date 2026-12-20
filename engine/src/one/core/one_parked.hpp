// core/one_parked.hpp - one/core: the parked state of a conversation as bytes in host RAM. ASD-STE100. Host code (C++17), no model name, no device type.
// The park store (core/one_park.hpp ParkStore) holds it. A backend ABI includes this header alone and returns it from its park call, so no family
// declares a second type and no wrap box is necessary (HOST-I, row E5-R3-INK-021). Lifted from core/one_serve_keep.hpp with no change of the body.
#ifndef STRATA_ONE_PARKED_HPP
#define STRATA_ONE_PARKED_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace strata {
namespace one {
namespace serve {

/* A parked conversation as bytes in host RAM. */
struct ParkedState {
    virtual ~ParkedState() = default;
    virtual size_t bytes() const = 0;
    virtual bool serialize(std::vector<uint8_t>& out) const { (void)out; return false; }   /* false = cannot be written */
    virtual std::vector<int> checkpoints() const { return {}; }   /* optional restore points inside a parked conversation (< prefix length) */
    virtual std::unique_ptr<ParkedState> clone() const { return nullptr; }   /* optional copy for non-destructive checkpoint/shared-start restore */
};

}  // namespace serve
}  // namespace one
}  // namespace strata

#endif  // STRATA_ONE_PARKED_HPP
