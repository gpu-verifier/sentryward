#include "sentryward/support/sha256.h"

#include <openssl/evp.h>

namespace sentryward {

Sha256::Sha256() : context_(EVP_MD_CTX_new()) {
  if (context_ && EVP_DigestInit_ex(context_, EVP_sha256(), nullptr) != 1) {
    EVP_MD_CTX_free(context_);
    context_ = nullptr;
  }
}

Sha256::~Sha256() { EVP_MD_CTX_free(context_); }

bool Sha256::ok() const noexcept { return context_ != nullptr; }

bool Sha256::Update(const void* data, std::size_t size) {
  return !size || EVP_DigestUpdate(context_, data, size) == 1;
}

std::optional<Sha256Digest> Sha256::Final() {
  Sha256Digest digest{};
  unsigned size = 0;
  if (EVP_DigestFinal_ex(context_, digest.data(), &size) != 1 || size != kSha256Bytes) return std::nullopt;
  return digest;
}

std::optional<Sha256Digest> Sha256Of(const void* data, std::size_t size) {
  Sha256Digest digest{};
  unsigned length = 0;
  if (!EVP_Digest(data, size, digest.data(), &length, EVP_sha256(), nullptr) || length != kSha256Bytes)
    return std::nullopt;
  return digest;
}

std::string HexDigest(const Sha256Digest& digest) {
  constexpr char hex[] = "0123456789abcdef";
  std::string text;
  text.reserve(2 * kSha256Bytes);
  for (const auto byte : digest) {
    text.push_back(hex[byte >> 4]);
    text.push_back(hex[byte & 15]);
  }
  return text;
}

}  // namespace sentryward
