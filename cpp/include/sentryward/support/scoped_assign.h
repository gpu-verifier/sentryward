#pragma once

#include <type_traits>
#include <utility>

namespace sentryward {

// Saves `target` on construction and moves the saved value back on destruction, so that a
// scoped change of a member is undone on every exit, unwinding included. Guards declared in
// one scope restore in reverse declaration order.
template<class T> class ScopedAssign final {
 public:
  explicit ScopedAssign(T& target):target_(target),saved_(target) {}
  // Saves `target`, then assigns `value` to it.
  ScopedAssign(T& target,std::type_identity_t<T> value):target_(target),saved_(target) {target=std::move(value);}
  ScopedAssign(const ScopedAssign&)=delete;
  ScopedAssign& operator=(const ScopedAssign&)=delete;
  ~ScopedAssign() {target_=std::move(saved_);}

 private:
  T& target_;
  T saved_;
};

}  // namespace sentryward
