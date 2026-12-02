/* Independent host verification of pinned MXU1 cap448 BF16 seeded semantics.
 * Inputs are source FP8 row-major A[1024,768], W[768,768]. Output is BF16
 * row-major Y[1024,768]. This is not a device program or compiler schedule.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint16_t tile_lane(const uint8_t *a, const uint8_t *w, uint16_t seed) {
  int8_t exponent[32], sign[32];
  uint8_t significand[32];
  int largest = seed ? ((seed >> 7) & 255) - 127 : -1024;
  for (int i = 0; i < 32; ++i) {
    uint8_t left = a[i], right = w[i];
    if (!left || !right) {
      exponent[i] = -128;
      significand[i] = 0;
      sign[i] = 0;
      continue;
    }
    unsigned product = (8u | (left & 7u)) * (8u | (right & 7u));
    unsigned carry = product >> 7;
    int e = ((left >> 3) & 15) + ((right >> 3) & 15) - 14 + (int)carry;
    exponent[i] = (int8_t)e;
    significand[i] = (uint8_t)(128u | ((carry ? product : product << 1) & 127u));
    sign[i] = (int8_t)((left ^ right) >> 7);
    if (e > largest) largest = e;
  }
  int anchor = largest + 7;
  int64_t total = 0;
  for (int i = 0; i < 32; ++i) {
    if (!significand[i]) continue;
    int shift = anchor - exponent[i];
    uint64_t amount = shift >= 64 ? 0 : ((uint64_t)significand[i] << 24) >> shift;
    total += sign[i] ? -(int64_t)amount : (int64_t)amount;
  }
  int pe = (seed >> 7) & 255, pm = seed & 127;
  int shift = anchor - (pe - 127) - 24;
  uint64_t sig = (pe ? 128u : 0u) | (unsigned)pm;
  uint64_t previous = 0;
  if (shift < 32 && shift >= -31)
    previous = shift >= 0 ? sig >> shift : (sig << -shift) & 0xffffffffu;
  total += (seed & 0x8000u) ? -(int64_t)previous : (int64_t)previous;
  uint32_t wrapped = (uint32_t)total;
  int64_t signed_total = wrapped >= 0x80000000u ? (int64_t)wrapped - 0x100000000LL : (int64_t)wrapped;
  if (!signed_total) return 0;
  unsigned negative = signed_total < 0;
  uint64_t magnitude = negative ? (uint64_t)-signed_total : (uint64_t)signed_total;
  int lead = 63 - __builtin_clzll(magnitude);
  int round_shift = lead > 7 ? lead - 7 : 0;
  uint64_t rounded = magnitude >> round_shift;
  uint64_t remainder = round_shift ? magnitude & ((1ULL << round_shift) - 1) : 0;
  if (round_shift && (remainder > (1ULL << (round_shift - 1)) ||
                      (remainder == (1ULL << (round_shift - 1)) && (rounded & 1))))
    ++rounded;
  if (rounded >= 256) { rounded >>= 1; ++lead; }
  int result_exponent = lead + anchor - 31 + 127;
  if (result_exponent <= 0) return 0;
  if (result_exponent >= 255) return (uint16_t)((negative << 15) | 0x7f7f);
  return (uint16_t)((negative << 15) | (result_exponent << 7) | (rounded & 127));
}

int main(int argc, char **argv) {
  if (argc != 4) {
    fprintf(stderr, "usage: oracle SOURCE_A SOURCE_W OUTPUT_BF16\n");
    return 2;
  }
  enum { M = 1024, N = 768, K = 768 };
  uint8_t *a = malloc((size_t)M * K), *w = malloc((size_t)N * K);
  uint16_t *y = malloc((size_t)M * N * sizeof(uint16_t));
  if (!a || !w || !y) return 3;
  FILE *f = fopen(argv[1], "rb");
  if (!f || fread(a, 1, (size_t)M * K, f) != (size_t)M * K || fgetc(f) != EOF) return 4;
  fclose(f);
  f = fopen(argv[2], "rb");
  if (!f || fread(w, 1, (size_t)N * K, f) != (size_t)N * K || fgetc(f) != EOF) return 5;
  fclose(f);
#pragma omp parallel for schedule(static)
  for (int row = 0; row < M; ++row) {
    for (int col = 0; col < N; ++col) {
      uint16_t partial = 0;
      for (int k = 0; k < K; k += 32)
        partial = tile_lane(a + (size_t)row * K + k, w + (size_t)col * K + k, partial);
      if (partial) {
        int exponent = (partial >> 7) & 255;
        if (exponent <= 15 || exponent >= 255) abort();
        partial = (uint16_t)((partial & 0x807f) | ((exponent - 15) << 7));
      }
      y[(size_t)row * N + col] = partial;
    }
  }
  f = fopen(argv[3], "wb");
  if (!f || fwrite(y, sizeof(uint16_t), (size_t)M * N, f) != (size_t)M * N) return 6;
  fclose(f);
  free(a); free(w); free(y);
  return 0;
}
