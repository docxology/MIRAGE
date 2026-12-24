// Complete-window loss or pre-action occupancy. A zero-probability event
// receives the same floor and uniform restart as models._clone_scores.
#include <algorithm>
#include <cmath>
#include <numeric>

extern "C" double passes_counted(const double *t, const int *obs, const int *act,
                                 const int *state, int n, int seg, double *counts,
                                 int symbols, int *floored, int restart) {
  constexpr int K = 32;
  constexpr double floor_probability = 1e-300;
  const int N = symbols * K;
  double alpha[K], next[K];
  double loss = 0;
  *floored = 0;
  std::fill_n(alpha, K, 1. / K);
  for (int i = 0; i < n; i++) {
    // The last action of a concatenated walk is padding. Do not score
    // an imaginary transition from one walk to another.
    if (restart && (i + 1) % restart == 0) {
      std::fill_n(alpha, K, 1. / K);
      continue;
    }
    if (seg) {
      if (i % seg == 0)
        std::fill_n(alpha, K, 1. / K);
    } else
      for (int j = 0; j < K; j++)
        counts[state[i] * N + K * obs[i] + j] += alpha[j];
    std::fill_n(next, K, 0.);
    auto block = t + (act[i] * N + K * obs[i]) * N + K * obs[i + 1];
    for (int j = 0; j < K; j++)
      for (int l = 0; l < K; l++)
        next[l] += alpha[j] * block[j * N + l];
    double z = std::accumulate(next, next + K, 0.);
    if (!std::isfinite(z) || z < 0)
      return NAN;
    if (z <= floor_probability) {
      ++*floored;
      z = floor_probability;
      std::fill_n(alpha, K, 1. / K);
    } else {
      for (int j = 0; j < K; j++)
        alpha[j] = next[j] / z;
    }
    if (seg)
      loss -= std::log2(std::min(z, 1.));
  }
  return loss / n;
}

// Preserve the original callable symbol for numerical tools using its ABI.
extern "C" double passes(const double *t, const int *obs, const int *act,
                         const int *state, int n, int seg, double *counts,
                         int symbols) {
  int floored = 0;
  return passes_counted(t, obs, act, state, n, seg, counts, symbols, &floored, 0);
}
