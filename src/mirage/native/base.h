// Float64, one worker per process. No pose labels, validation data or test data
// enter this executable.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
namespace fs = std::filesystem;
using Vec = vector<double>;
constexpr int K = 32, M = MIRAGE_SYMBOLS, N = K * M, A = 3, B = 64, L = 32,
              R = A * N, S = MIRAGE_STEPS, W = 20000;
constexpr double pi = 3.14159265358979323846, ln2 = 0.69314718055994530942;
void check(bool ok, const string &s) {
  if (!ok)
    throw runtime_error(s);
}
template <class T> void readarr(ifstream &f, vector<T> &x) {
  f.read((char *)x.data(), x.size() * sizeof(T));
  check(bool(f), "input length");
}
struct Data {
  Vec p0;
  vector<int> starts, actions, obs, idx, offsets;
  array<int, R + 1> row{};
  int block[A][M][M]{}, stride[A][M]{};
  Data(fs::path path) : starts(B * S), actions(W), obs(W) {
    Vec dense(R * N);
    ifstream in(path, ios::binary);
    readarr(in, dense);
    readarr(in, obs);
    readarr(in, actions);
    readarr(in, starts);
    for (int a = 0; a < A; a++)
      for (int m = 0; m < M; m++) {
        int off = p0.size();
        for (int i = 0; i < K; i++) {
          int r = a * N + m * K + i;
          row[r] = p0.size();
          for (int j = 0; j < N; j++)
            if (dense[r * N + j] > 0) {
              if (i == 0 && j % K == 0)
                block[a][m][j / K] = p0.size();
              p0.push_back(dense[r * N + j]);
              idx.push_back(r * N + j);
            }
          if (i == 0)
            stride[a][m] = p0.size() - off;
          check(int(p0.size() - row[r]) == stride[a][m],
                "inconsistent support");
        }
      }
    for (int st : starts)
      check(st >= 0 && st + L < W, "start");
    row[R] = p0.size();
    check(!p0.empty(), "support");
    for (int t = 0; t < W - 1; t++) {
      check(actions[t] >= 0 && actions[t] < A && obs[t] >= 0 && obs[t] < M &&
                obs[t + 1] >= 0 && obs[t + 1] < M,
            "training index");
      int o = block[actions[t]][obs[t]][obs[t + 1]];
      check(idx.at(o) == (actions[t] * N + obs[t] * K) * N + obs[t + 1] * K,
            "block mask");
      offsets.push_back(o);
    }
  }
  void write(const fs::path &path, const Vec &x) const {
    Vec T(N * R);
    for (size_t i = 0; i < x.size(); i++)
      T[idx[i]] = x[i];
    ofstream f(path, ios::binary);
    f.write((const char *)T.data(), T.size() * 8);
    check(bool(f), "write");
  }
};
// Scaled forward probabilities and backward messages on observed symbol blocks.
// The derivative of the negative log prediction product is -sum_t alpha_i
// beta_j / Z_t.
double likelihood(const Data &d, const Vec &T, int step, Vec &grad) {
  fill(grad.begin(), grad.end(), 0.);
  double bits = 0;
  for (int b = 0; b < B; b++) {
    int s = d.starts[step * B + b];
    double alpha[L + 1][K], inv[L];
    fill_n(alpha[0], K, 1. / K);
    for (int t = 0; t < L; t++) {
      auto q = alpha[t + 1];
      fill_n(q, K, 0.);
      int k = d.stride[d.actions[s + t]][d.obs[s + t]];
      auto p = T.data() + d.offsets[s + t];
      for (int i = 0; i < K; i++) {
        double z = alpha[t][i];
        for (int j = 0; j < K; j++)
          q[j] += z * p[k * i + j];
      }
      double sum = accumulate(q, q + K, 0.);
      check(sum > 1e-300 && isfinite(sum), "zero or nonfinite prediction");
      inv[t] = 1 / sum;
      bits -= log(sum);
      for (int j = 0; j < K; j++)
        q[j] *= inv[t];
    }
    double be[2][K];
    fill_n(be[0], K, 1.);
    for (int t = L - 1; t >= 0; t--) {
      int k = d.stride[d.actions[s + t]][d.obs[s + t]], id = d.offsets[s + t];
      auto out = be[t % 2];
      auto next = be[(t + 1) % 2];
      double z[K];
      for (int j = 0; j < K; j++)
        z[j] = next[j] * inv[t];
      for (int i = 0; i < K; i++) {
        double x = alpha[t][i];
        auto p = T.data() + id + i * k;
        auto g = grad.data() + id + i * k;
        double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int j = 0; j < K; j += 4) {
          s0 += p[j] * z[j];
          s1 += p[j + 1] * z[j + 1];
          s2 += p[j + 2] * z[j + 2];
          s3 += p[j + 3] * z[j + 3];
          for (int l = 0; l < 4; l++)
            g[j + l] -= x * z[j + l];
        }
        out[i] = (s0 + s1) + (s2 + s3);
      }
    }
  }
  for (auto &v : grad)
    v /= B * L * ln2;
  return bits / (B * L * ln2);
}
