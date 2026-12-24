// Equal-length contexts from the training walk. Smoothed clone probabilities
// per source time.
constexpr int Ctx = B * L;
using Gamma = array<double, K>;
using Block = array<Gamma, K>;
using Cross = array<Block, M>;
using Perm = array<int, K>;
using Maps = array<Perm, M>;
using Samples = vector<Gamma>;
Samples posterior(const Fit &f, int begin) {
  Samples y(Ctx);
  auto &d = f.d;
  for (int s = 0; s < Ctx; s += L) {
    Gamma prior;
    prior.fill(1. / K);
    for (int t = 0; t < L; t++) {
      y[s + t] = prior;
      prior.fill(0);
      int i = begin + s + t;
      auto z = f.p.data() + d.offsets[i];
      int stride = d.stride[d.actions[i]][d.obs[i]];
      for (int k = 0; k < K; k++)
        for (int j = 0; j < K; j++)
          prior[j] += y[s + t][k] * z[k * stride + j];
      double sum = accumulate(prior.begin(), prior.end(), 0.);
      check(sum > 1e-300, "forward scaling");
      for (double &v : prior)
        v /= sum;
    }
    Gamma beta;
    beta.fill(1.);
    for (int t = L - 1; t >= 0; t--) {
      int i = begin + s + t;
      auto z = f.p.data() + d.offsets[i];
      int stride = d.stride[d.actions[i]][d.obs[i]];
      Gamma h{};
      for (int k = 0; k < K; k++) {
        for (int j = 0; j < K; j++)
          h[k] += beta[j] * z[k * stride + j];
        y[s + t][k] *= h[k];
      }
      double sum = accumulate(y[s + t].begin(), y[s + t].end(), 0.);
      check(sum > 1e-300, "backward scaling");
      for (int k = 0; k < K; k++) {
        beta[k] = h[k] / sum;
        y[s + t][k] /= sum;
      }
    }
  }
  return y;
}
Cross overlap(const Samples &r, const Samples &d, const Data &D, int begin) {
  Cross x{};
  for (int i = 0; i < Ctx; i++) {
    auto &c = x[D.obs[begin + i]];
    for (int k = 0; k < K; k++)
      for (int j = 0; j < K; j++)
        c[k][j] += r[i][k] * d[i][j];
  }
  double total = 0;
  for (auto &c : x)
    for (auto &row : c)
      for (double v : row)
        total += v;
  check(abs(total - Ctx) < 1e-8, "posterior mass");
  return x;
}
// Hungarian algorithm for maximum weight perfect matching. Return donor column
// per recipient row.
Perm best(const Block &c) {
  double u[K + 1]{}, v[K + 1]{};
  int p[K + 1]{}, prev[K + 1]{};
  for (int i = 1; i <= K; i++) {
    p[0] = i;
    int j0 = 0;
    double low[K + 1];
    fill_n(low, K + 1, INFINITY);
    bool used[K + 1]{};
    do {
      used[j0] = true;
      int i0 = p[j0], next = 0;
      double val = INFINITY;
      for (int j = 1; j <= K; j++)
        if (!used[j]) {
          double now = -c[i0 - 1][j - 1] - u[i0] - v[j];
          if (now < low[j])
            low[j] = now, prev[j] = j0;
          if (low[j] < val)
            val = low[j], next = j;
        }
      check(next != 0, "invalid assignment");
      for (int j = 0; j <= K; j++)
        if (used[j])
          u[p[j]] += val, v[j] -= val;
        else
          low[j] -= val;
      j0 = next;
    } while (p[j0] != 0);
    do {
      int next = prev[j0];
      p[j0] = p[next];
      j0 = next;
    } while (j0);
  }
  Perm out{};
  for (int j = 1; j <= K; j++)
    out[p[j] - 1] = j - 1;
  return out;
}
double quality(const Block &c, const Perm &p) {
  double x = 0;
  array<bool, K> seen{};
  for (int k = 0; k < K; k++) {
    check(p[k] >= 0 && p[k] < K && !seen[p[k]], "permutation");
    seen[p[k]] = true;
    x += c[k][p[k]];
  }
  return x;
}
Perm order(const Gamma &v) {
  Perm p;
  iota(p.begin(), p.end(), 0);
  stable_sort(p.begin(), p.end(), [&](int i, int j) { return v[i] < v[j]; });
  return p;
}
#include "pose.inc"
struct Alignment {
  vector<int> pose;
  Maps chosen{}, random{};
  Cross transport{};
  ofstream log, sample;
  Alignment(int seed, fs::path dir, const string &arm) {
    mt19937 g(143701 + seed);
    for (auto &p : random) {
      iota(p.begin(), p.end(), 0);
      for (int j = K - 1; j > 0; j--)
        swap(p[j], p[g() % (j + 1)]);
      Block fake{};
      for (int i = 0; i < K; i++)
        fake[i][p[i]] = 1;
      check(best(fake) == p, "known relabeling");
    }
    if (arm == "posterior" || arm == "usage" || arm == "soft" ||
        arm == "marginal" || arm == "pose") {
      log.open(dir / "align.csv");
      log << setprecision(17)
          << "step,train_raw,train_fit,raw,fit,usage,random,fraction_"
             "reassigned,source_recovery,score_loss\n";
      if (arm == "posterior" && seed % 5 == 0)
        sample.open(dir / "checks.csv");
    }
  }
  void learn(const Fit &a, const Fit &d, int t, const string &arm) {
    auto ar = posterior(a, 0), ad = posterior(d, 0);
    auto c = overlap(ar, ad, a.d, 0),
         val = overlap(posterior(a, 10000), posterior(d, 10000), a.d, 10000);
    if (arm == "pose") {
      check(pose.size() == W, "pose data");
      c = conditionOnPose(ar, ad, a.d, 0, pose);
      val = conditionOnPose(posterior(a, 10000), posterior(d, 10000), a.d,
                            10000, pose);
    }
    double fit = 0, trainRaw = 0, trainFit = 0, raw = 0, use = 0, rng = 0;
    int reassign = 0;
    int correct = 0;
    double loss = 0;
    auto same = overlap(ad, ad, a.d, 0);
    for (int m = 0; m < M; m++) {
      auto match = best(c[m]);
      Gamma row{}, col{};
      for (int i = 0; i < K; i++)
        for (int j = 0; j < K; j++) {
          row[i] += c[m][i][j];
          col[j] += c[m][i][j];
        }
      double den = accumulate(row.begin(), row.end(), 0.);
      if (den == 0) {
        for (int i = 0; i < K; i++) {
          chosen[m][i] = i;
          transport[m][i].fill(0.);
          transport[m][i][i] = 1;
        }
        continue;
      }
      auto ri = order(row), ci = order(col);
      Perm rank{}, orig{};
      for (int i = 0; i < K; i++)
        rank[ri[i]] = ci[i], orig[i] = i;
      chosen[m] = arm == "usage" ? rank : match;
      for (int i = 0; i < K; i++) {
        reassign += chosen[m][i] != i;
        for (int j = 0; j < K; j++)
          transport[m][i][j] = (arm == "marginal" || col[j] < 1e-200)
                                   ? row[i] / den
                                   : c[m][i][j] / col[j];
      }
      trainFit += quality(c[m], match);
      trainRaw += quality(c[m], orig);
      fit += quality(val[m], match);
      raw += quality(val[m], orig);
      use += quality(val[m], rank);
      rng += quality(val[m], random[m]);
      // Permute an identical shadow's signatures and test recovery.
      Block dup{};
      for (int i = 0; i < K; i++)
        for (int j = 0; j < K; j++)
          dup[i][random[m][j]] = same[m][i][j];
      auto undo = best(dup);
      for (int i = 0; i < K; i++)
        correct += undo[i] == random[m][i];
      loss += abs(quality(dup, undo) - quality(same[m], orig));
      if (sample.is_open() && (t == 0 || t == 200 || t == 1000 || t == 1975)) {
        sample << setprecision(17) << t << ',' << m << ','
               << quality(c[m], match);
        for (auto &v : c[m])
          for (double x : v)
            sample << ',' << x;
        sample << '\n';
      }
    }
    check(trainFit >= trainRaw - 1e-9 && loss < 1e-8, "assignment control");
    log << t + 1 << ',' << trainRaw / Ctx << ',' << trainFit / Ctx << ','
        << raw / Ctx << ',' << fit / Ctx << ',' << use / Ctx << ',' << rng / Ctx
        << ',' << double(reassign) / N << ',' << double(correct) / N << ','
        << loss / Ctx << '\n';
  }
  Row apply(const Row &don, const string &arm) {
    Row x{};
    for (int r = 0; r < R; r += K) {
      int m = r % N / K;
      for (int i = 0; i < K; i++) {
        if (arm == "soft" || arm == "marginal") {
          for (int j = 0; j < K; j++)
            x[r + i] += don[r + j] * transport[m][i][j];
        } else
          x[r + i] = don[r + (arm == "random" ? random[m][i] : chosen[m][i])];
      }
      double ref = accumulate(don.begin() + r, don.begin() + r + K, 0.);
      double got = accumulate(x.begin() + r, x.begin() + r + K, 0.);
      check(abs(ref - got) < 1e-12, "group total");
    }
    return x;
  }
};
