#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <string>

struct evp_md_ctx_st;

namespace sentryward {

inline constexpr std::size_t kSha256Bytes = 32;
using Sha256Digest = std::array<unsigned char, kSha256Bytes>;

// Streaming SHA-256 (OpenSSL EVP). A failing OpenSSL call is reported, not thrown, so that each
// caller raises its own error.
class Sha256 final {
 public:
  Sha256();
  ~Sha256();
  Sha256(const Sha256&) = delete;
  Sha256& operator=(const Sha256&) = delete;

  // Whether the digest context was created and initialised.
  [[nodiscard]] bool ok() const noexcept;
  // Hashes `size` bytes at `data` (nothing for size 0); false when OpenSSL fails.
  [[nodiscard]] bool Update(const void* data, std::size_t size);
  // The digest of the bytes so far; nullopt when OpenSSL fails.
  [[nodiscard]] std::optional<Sha256Digest> Final();

 private:
  evp_md_ctx_st* context_;
};

// The digest of `size` bytes at `data` in one call; nullopt when OpenSSL fails.
[[nodiscard]] std::optional<Sha256Digest> Sha256Of(const void* data, std::size_t size);

// Lowercase hexadecimal text of a digest (64 characters).
[[nodiscard]] std::string HexDigest(const Sha256Digest& digest);

}  // namespace sentryward
