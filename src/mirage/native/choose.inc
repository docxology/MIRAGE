if (offset) {
  int k = arm == "Dhalf"             ? int(nearbyint(t * .5))
          : arm == "D128lag"         ? max(0, t - 128)
          : arm == "self"            ? t
          : arm.substr(1) == "block" ? (t < (S / 64) * 64 ? (t ^ 32) : t)
          : arm.substr(1) == "swap"  ? min(S - 1, t ^ 1)
          : arm.substr(1) == "late"  ? max(0, t - 32)
                                     : min(S - 1, t + 32);
  x = arm[0] == 'D' ? donorTape[k] : tape[k];
  if (arm != "self")
    normalize(x, target);
} else if (split) {
  // D and R histories through t-1 are kept pure, mixing is temporary.
  pm = d->m;
  pv = d->v;
  d->propose(t);
  prepareR(b, a, t);
  check(gap(d->tv, don) < 1e-14, "native drift");
  bool fresh = arm[2] == 'Z';
  Fit &base = arm[0] == 'R' ? b : *d;
  auto &z = arm[1] == 'R' ? b.g : d->g;
  auto &first = (arm[2] == 'R' || arm[2] == 'M') ? b.m : pm;
  auto &second = (arm[2] == 'R' || arm[2] == 'V') ? b.v : pv;
  double b1 = 1 - pow(.9, t + 1), b2 = 1 - pow(.999, t + 1);
  for (int j = 0; j < a.size; j++) {
    double y = z[j];
    double m = fresh ? y : (.9 * first[j] + (1 - .9) * y) / b1;
    double vv = fresh ? y * y : (.999 * second[j] + (1 - .999) * y * y) / b2;
    base.delta[j] = -m / (sqrt(vv) + 1e-8);
  }
  base.trial(base.nominal);
  x = base.tv;
  normalize(x, target);
  remember(b, t);
  // A D-base counterfactual temporarily changed its trial. Restore the native
  // step.
  if (arm[0] == 'D') {
    for (int j = 0; j < a.size; j++)
      d->delta[j] = -(d->m[j] / b1) / (sqrt(d->v[j] / b2) + 1e-8);
    d->trial(d->nominal);
  }
  d->commit(t);
} else if (arm == "online32" || arm == "midonly" || arm == "midout" ||
           arm == "R100" || arm == "D100" || arm == "R500" || arm == "D500" ||
           arm == "rank" || arm == "coherent" || arm == "gini") {
  prepareR(b, a, t);
  remember(b, t);
  b.trial(b.nominal);
  if (arm == "online32") {
    if (t == 0)
      fill_n(ring, 32, b.tv);
    x = ring[t % 32];
    ring[t % 32] = b.tv;
    normalize(x, target);
  } else if (arm == "midonly" || arm == "midout") {
    if ((arm == "midonly") == (t >= 100 && t < 500)) {
      x = b.tv;
      normalize(x, target);
    }
  } else if (arm == "coherent") {
    Row target_profile = b.tv;
    normalize(target_profile, target);
    for (int m = 0; m < M; m++) {
      Block reward{};
      for (int i = 0; i < K; i++)
        for (int j = 0; j < K; j++)
          for (int ac = 0; ac < A; ac++) {
            int z = ac * N + m * K;
            reward[i][j] -= abs(target_profile[z + i] - don[z + j]);
          }
      auto map = best(reward);
      quality(reward, map);
      for (int ac = 0; ac < A; ac++) {
        int z = ac * N + m * K;
        for (int i = 0; i < K; i++)
          x[z + i] = don[z + map[i]];
      }
    }
  } else if (arm == "rank" || arm == "gini") {
    if (arm == "gini") {
      for (int r = 0; r < R; r++) {
        double z = 0;
        for (int j = D.row[r]; j < D.row[r + 1]; j++)
          z += a.p[j] * a.p[j];
        b.tv[r] = 1 - z;
      }
    }
    // Permute amounts separately for each action and source symbol.
    for (int r = 0; r < R; r += K) {
      array<int, K> order;
      iota(order.begin(), order.end(), r);
      stable_sort(order.begin(), order.end(),
                  [&](int i, int j) { return b.tv[i] < b.tv[j]; });
      Row::const_iterator start = don.begin() + r;
      array<double, K> sorted;
      copy_n(start, K, sorted.begin());
      sort(sorted.begin(), sorted.end());
      for (int j = 0; j < K; j++)
        x[order[j]] = sorted[j];
    }
  } else if ((t < stoi(arm.substr(1))) == (arm[0] == 'R')) {
    x = b.tv;
    normalize(x, target);
  }
} else {
#include "assignment.inc"
}
