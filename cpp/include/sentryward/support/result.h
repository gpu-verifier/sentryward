#pragma once

#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

namespace sentryward {

// The error of a failed Result, as returned by Fail(error). It converts to every Result whose error
// type it constructs, so `return Fail(error);` needs no spelled-out Result type.
template <typename E>
struct Failed final {
  E error;
};

template <typename E>
[[nodiscard]] Failed<std::decay_t<E>> Fail(E&& error) {
  return Failed<std::decay_t<E>>{std::forward<E>(error)};
}

template <typename T, typename E>
class Result final {
 public:
  // A success holding `value`. Implicit only when T and E do not convert into each other, so a
  // returned value cannot be taken for an error.
  Result(T value)
    requires(!std::is_convertible_v<T, E> && !std::is_convertible_v<E, T>)
      : storage_(Value{std::move(value)}) {}

  template <typename F>
    requires std::is_constructible_v<E, F>
  Result(Failed<F> failed) : storage_(Error{E(std::move(failed.error))}) {}

  [[nodiscard]] static Result Success(T value) {
    return Result(Value{std::move(value)});
  }

  [[nodiscard]] static Result Failure(E error) {
    return Result(Error{std::move(error)});
  }

  [[nodiscard]] bool has_value() const noexcept {
    return std::holds_alternative<Value>(storage_);
  }

  [[nodiscard]] explicit operator bool() const noexcept { return has_value(); }

  [[nodiscard]] T& value() & {
    requireValue();
    return std::get<Value>(storage_).value;
  }

  [[nodiscard]] const T& value() const& {
    requireValue();
    return std::get<Value>(storage_).value;
  }

  [[nodiscard]] T&& value() && {
    requireValue();
    return std::move(std::get<Value>(storage_).value);
  }

  [[nodiscard]] E& error() & {
    requireError();
    return std::get<Error>(storage_).error;
  }

  [[nodiscard]] const E& error() const& {
    requireError();
    return std::get<Error>(storage_).error;
  }

  [[nodiscard]] E&& error() && {
    requireError();
    return std::move(std::get<Error>(storage_).error);
  }

 private:
  struct Value final {
    T value;
  };

  struct Error final {
    E error;
  };

  explicit Result(Value value) : storage_(std::move(value)) {}
  explicit Result(Error error) : storage_(std::move(error)) {}

  void requireValue() const {
    if (!has_value()) {
      throw std::logic_error("Result does not contain a value");
    }
  }

  void requireError() const {
    if (has_value()) {
      throw std::logic_error("Result does not contain an error");
    }
  }

  std::variant<Value, Error> storage_;
};

template <typename E>
class Result<void, E> final {
 public:
  template <typename F>
    requires std::is_constructible_v<E, F>
  Result(Failed<F> failed) : storage_(Error{E(std::move(failed.error))}) {}

  [[nodiscard]] static Result Success() { return Result(Value{}); }

  [[nodiscard]] static Result Failure(E error) {
    return Result(Error{std::move(error)});
  }

  [[nodiscard]] bool has_value() const noexcept {
    return std::holds_alternative<Value>(storage_);
  }

  [[nodiscard]] explicit operator bool() const noexcept { return has_value(); }

  void value() const {
    if (!has_value()) {
      throw std::logic_error("Result does not contain a value");
    }
  }

  [[nodiscard]] E& error() & {
    requireError();
    return std::get<Error>(storage_).error;
  }

  [[nodiscard]] const E& error() const& {
    requireError();
    return std::get<Error>(storage_).error;
  }

  [[nodiscard]] E&& error() && {
    requireError();
    return std::move(std::get<Error>(storage_).error);
  }

 private:
  struct Value final {};

  struct Error final {
    E error;
  };

  explicit Result(Value value) : storage_(value) {}
  explicit Result(Error error) : storage_(std::move(error)) {}

  void requireError() const {
    if (has_value()) {
      throw std::logic_error("Result does not contain an error");
    }
  }

  std::variant<Value, Error> storage_;
};

}  // namespace sentryward
