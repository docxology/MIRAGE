#pragma once
#include "base.h"
void scale_direction(const Data &d, const Vec &p, Vec &delta, int t,
                     bool shuffled) {
  // Only the already bias-corrected logit direction changes.

  mt19937 rng(0x5eca1e + t);
  Vec weights;
  for (int r = 0; r < R; r++) {
    int a = d.row[r], b = d.row[r + 1];
    double center = 0;
    weights.resize(b - a);
    for (int j = a; j < b; j++) {
      center += p[j] * delta[j];
      weights[j - a] = 1 / sqrt(clamp((b - a) * p[j], .0625, 16.));
    }
    if (shuffled)
      for (int k = b - a - 1; k > 0; k--)
        swap(weights[k], weights[rng() % (k + 1)]);
    for (int j = a; j < b; j++)
      delta[j] = weights[j - a] * (delta[j] - center);
  }
}

struct Fit {
  const Data &d;
  string name;
  bool root;
  fs::path dir;
  int size;
  Vec p, x, g, h, m, v, delta, w, q, reference;
  array<double, R> tv{};
  double got_tv = 0, got_mae = 0, got_max = 0;
  int got_misses = 0;
  double eps = 1e-8, loss = 0, nominal = 0, rate = 0, target = 0, rawtv = 0,
         prior = 0;
  ofstream logbook, targets;
  bool use_h = false, guard = false, veto = false, shortened = false;
  array<double, R> row_rate{};
  bool guarded(int i) const {
    return guard || (name == "rare_guard" && p[i] < 1e-6) ||
           (name == "common_guard" && p[i] >= 1e-6);
  }
  Fit(const Data &D, string arm, fs::path out, string donor = "")
      : d(D), name(arm),
        root(arm != "logit" && arm != "row_logit" && arm != "logit_matched" &&
             arm != "rate_logit" && arm != "fixed_logit" &&
             arm != "half_logit" && arm != "twice_logit" &&
             arm != "sqrt_signal_logit" && arm != "rotate_logit" &&
             arm != "pool_logit"),
        dir(out / arm), size(D.p0.size()), p(size), x(size), g(size), h(size),
        m(size), v(size), delta(size), w(size), q(size) {
    fs::create_directories(dir);
    if (name.rfind("eps12_", 0) == 0 || name.rfind("eps300_", 0) == 0) {
      eps = name.rfind("eps12_", 0) == 0 ? 1e-12 : 1e-300;
      name = name.substr(name.find('_') + 1);
      root = name == "root" || name == "p_signal_root";
    }
    if (name.rfind("post", 0) == 0 || name == "eg" || name == "em")
      root = false;
    use_h = name.rfind("hell_", 0) == 0;
    if (!donor.empty()) {
      reference.resize(S);
      ifstream f(out / donor / (use_h ? "hellinger.bin" : "budget.bin"),
                 ios::binary);
      readarr(f, reference);
    }
    logbook.open(dir / "steps.csv");
    logbook << setprecision(15)
            << "step,loss_pre,rate,target,raw_tv,tv,row_sd,row_max,hellinger,"
               "entropy,proposed_cross,accepted_cross,cross_mass,cross_gain,"
               "rare_gain,rare_adverse_gain,positive_work,zero,blocked,"
               "unchanged_rows,sign_flip,max_row_error,missed_rows,mae_row\n";
    targets.open(dir / "budget.bin", ios::binary);
    for (int i = 0; i < size; i++)
      x[i] = root ? 2 * sqrt(d.p0[i]) : log(d.p0[i] + 1e-30);
    trial(0);
    p = q;
  }
  array<double, R> expected{};
  void direction(int t) {
    guard = name == "p_signal_guard" || name == "hell_guard" ||
            name == "guard_slow" || name == "rate_guard" || name == "guard" ||
            name == "guard_matched" || name == "row_guard" ||
            (name == "guard_early" && t < 10) ||
            (name == "guard_late" && t >= 10);
    veto = name == "hell_veto" || name == "veto" || name == "veto_slow";
    loss = likelihood(d, p, t, g);
    double b1 = 1 - pow(.9, t + 1), b2 = 1 - pow(.999, t + 1);
    nominal = (root ? .6 : .1) * .5 * (1 + cos(pi * t / S));
    for (int r = 0; r < R; r++) {
      int a = d.row[r], b = d.row[r + 1];
      double base = 0, norm = 0;
      for (int i = a; i < b; i++) {
        base += g[i] * p[i];
        if (root)
          norm += x[i] * x[i];
      }
      for (int i = a; i < b; i++) {
        expected[r] = -base;
        h[i] = g[i] - base;
        double z = h[i] * (root ? 2 * x[i] / norm : p[i]);
        if (name == "p_signal_root" || name == "p_signal_guard")
          z = copysign(p[i], x[i]) * h[i];
        if (name == "sqrt_signal_logit")
          z = sqrt(p[i]) * h[i];
        g[i] = z;
        m[i] = .9 * m[i] + (1 - .9) * z;
        v[i] = .999 * v[i] + (1 - .999) * z * z;
        delta[i] = -(m[i] / b1) / (sqrt(v[i] / b2) + eps);
      }
    }
    if (name != "post_unit" && name.rfind("post", 0) == 0)
      scale_direction(d, p, delta, t, name.find("shuffle") != string::npos);
    if (name == "eg") {
      // Mirror step, subtracting the row mean leaves softmax invariant.
      for (int j = 0; j < size; j++)
        delta[j] = -h[j];
      nominal = 0.1 * .5 * (1 + cos(pi * t / S));
    }
    if (name == "em") {
      // Expected counts from the scaled forward/backward derivative.
      // Online EM with a positive pseudocount and Robbins-Monro averaging.
      for (int r = 0; r < R; r++) {
        int a = d.row[r], b = d.row[r + 1];
        double den = 0;
        for (int j = a; j < b; j++)
          den += max(0., -h[j] * p[j] + expected[r] * p[j]);
        if (den == 0) {
          fill(delta.begin() + a, delta.begin() + b, 0.);
          continue;
        }
        for (int j = a; j < b; j++) {
          double prob = (max(0., (expected[r] - h[j]) * p[j]) + 1e-9) /
                        (den + (b - a) * 1e-9);
          double rho = pow(1 + t / 10., -.6);
          delta[j] = log((1 - rho) * p[j] + rho * prob) - x[j];
        }
      }
      nominal = 1.;
    }
    if (t == 0 && name == "logit")
      d.write(dir / "grad.bin", g);
  }
  // Evaluate one scalar multiple of the bias-corrected Adam direction; no
  // moment changes here.
  double trial(double alpha) {
    double all = 0;
    for (int r = 0; r < R; r++) {
      int a = d.row[r], b = d.row[r + 1];
      double Z = 0;
      if (root) {
        for (int i = a; i < b; i++) {
          double y = x[i] + alpha * delta[i];
          if (guarded(i))
            y = copysign(
                max(copysign(1., x[i]) * y, max(.01 * abs(x[i]), 1e-30)), x[i]);
          else if (veto && x[i] * y < 0)
            y = x[i];
          w[i] = y;
          q[i] = y * y;
          Z += q[i];
        }
      } else {
        double top = -INFINITY;
        for (int i = a; i < b; i++) {
          w[i] = x[i] + alpha * delta[i];
          top = max(top, w[i]);
        }
        for (int i = a; i < b; i++) {
          q[i] = exp(w[i] - top);
          Z += q[i];
        }
      }
      check(isfinite(Z) && Z > 0, "normalization");
      double dist = 0, inv = 1 / Z;
      for (int i = a; i < b; i++) {
        q[i] *= inv;
        dist += abs(q[i] - p[i]);
      }
      tv[r] = dist * .5;
      if (use_h) {
        double hs = 0;
        for (int i = a; i < b; i++) {
          double z = sqrt(p[i]) - sqrt(q[i]);
          hs += z * z;
        }
        all += sqrt(hs * .5);
      } else
        all += tv[r];
    }
    return all / R;
  }
  void propose(int t) {
    direction(t);
    if (reference.empty()) {
      rate = nominal;
      target = rawtv = trial(rate);
      return;
    }
    target = reference[t];
    if (name.rfind("twice_", 0) == 0)
      target *= 2;
    if (name.rfind("half_", 0) == 0)
      target *= .5;
    double cap = root ? 19.2 : 32., lo = 0,
           hi = min(cap, t == 0 ? nominal * .125 : prior * 1.125 + 1e-15);
    double dl = 0, dh = trial(hi), best = hi, err = abs(dh - target);
    while (dh < target && hi < cap) {
      lo = hi;
      dl = dh;
      hi = min(hi * 2, cap);
      dh = trial(hi);
      if (abs(dh - target) < err) {
        err = abs(dh - target);
        best = hi;
      }
    }
    // Signed root paths need not be monotone. Retain the best feasible trial in
    // the bracket.
    if (dh >= target)
      for (int j = 0; j < 26 && err > target * 1e-5 + 1e-12; j++) {
        double u = clamp((target - dl) / (dh - dl), .1, .9);
        double mid = lo + (hi - lo) * u, dm = trial(mid);
        if (abs(dm - target) < err) {
          err = abs(dm - target);
          best = mid;
        }
        if (dm < target) {
          lo = mid;
          dl = dm;
        } else {
          hi = mid;
          dh = dm;
        }
      }
    if (target < err)
      best = 0;
    prior = rate = best;
    rawtv = trial(rate);
  }
  // Row-specific step on the Adam direction. Unlike a probability chord,
  // shorten before normalization.
  double trialrow(int r, double rate1) {
    int a = d.row[r], b = d.row[r + 1];
    double Z = 0;
    if (root) {
      for (int i = a; i < b; i++) {
        double y = x[i] + rate1 * delta[i];
        if (guard)
          y = copysign(max(copysign(1., x[i]) * y, max(.01 * abs(x[i]), 1e-30)),
                       x[i]);
        w[i] = y;
        q[i] = y * y;
        Z += q[i];
      }
    } else {
      double top = -INFINITY;
      for (int i = a; i < b; i++) {
        w[i] = x[i] + rate1 * delta[i];
        top = max(top, w[i]);
      }
      for (int i = a; i < b; i++) {
        q[i] = exp(w[i] - top);
        Z += q[i];
      }
    }
    check(isfinite(Z) && Z > 0, "row normalization");
    double dist = 0, inv = 1 / Z;
    for (int i = a; i < b; i++) {
      q[i] *= inv;
      dist += abs(q[i] - p[i]);
    }
    return .5 * dist;
  }
  void shorten(const array<double, R> &common, bool expand) {
    shortened = true;
    for (int r = 0; r < R; r++) {
      double goal = common[r], lo = 0, hi = rate, dl = 0, dh = tv[r];
      row_rate[r] = rate;
      if (goal == dh)
        continue;
      double best = hi, err = abs(dh - goal);
      if (expand)
        for (int expandStep=0; expandStep<64 && dh < goal && hi < 19.2; ++expandStep) {
          lo = hi;
          dl = dh;
          hi = min(max(hi * 2,1e-15), 19.2);
          dh = trialrow(r, hi);
          if (abs(dh - goal) < err) {
            err = abs(dh - goal);
            best = hi;
          }
        }
      if (dh >= goal)
        for (int j = 0; j < 50 && err > 1e-13; j++) {
          double u = clamp((goal - dl) / (dh - dl), .2, .8);
          double mid = lo + (hi - lo) * u, dm = trialrow(r, mid);
          if (abs(dm - goal) < err) {
            err = abs(dm - goal);
            best = mid;
          }
          if (dm < goal) {
            lo = mid;
            dl = dm;
          } else {
            hi = mid;
            dh = dm;
          }
        }
      if (goal < err)
        best = 0;
      row_rate[r] = best;
      trialrow(r, best);
    }
  }
  void commit(int t, const array<double, R> *common = nullptr) {
    double row_err = 0, sum = 0, sq = 0, hh = 0, entropy = 0, maxrow = 0,
           crossmass = 0, crossgain = 0, raregain = 0, adverse = 0, work = 0;
    int missed = 0;
    double abs_miss = 0;
    int proposed = 0, accepted = 0, zero = 0, blocked = 0, stalled = 0,
        flips = 0;
    for (int r = 0; r < R; r++) {
      int a = d.row[r], b = d.row[r + 1];
      double ds = 0, hs = 0;
      double f = common && !shortened && tv[r] > 0
                     ? min(1., (*common)[r] / tv[r])
                     : 1.;
      double scale = 0;
      if (root && (!common || shortened)) {
        for (int i = a; i < b; i++)
          scale += w[i] * w[i];
        scale = 2 / sqrt(scale);
      }
      for (int i = a; i < b; i++) {
        double old = x[i],
               raw = old + (shortened ? row_rate[r] : rate) * delta[i];
        bool cross = root && old * raw < 0, allow = root && old * w[i] < 0;
        proposed += cross;
        accepted += allow;
        blocked +=
            root && (guarded(i) || veto) && raw != w[i] &&
            (guarded(i) ? copysign(1., old) * raw < max(.01 * abs(old), 1e-30)
                        : cross);
        double to = f == 1 ? q[i] : (1 - f) * p[i] + f * q[i];
        check(isfinite(to) && to >= 0, "invalid probability");
        double change = to - p[i], up = max(change, 0.);
        if (allow) {
          crossmass += to;
          crossgain += up;
        }
        if (p[i] < 1e-6) {
          raregain += up;
          if (h[i] > 0)
            adverse += up;
        }
        work -= change * h[i];
        ds += abs(change);
        double z = sqrt(p[i]) - sqrt(to);
        hs += z * z;
        if (to > 0)
          entropy -= to * log(to);
        else
          zero++;
        if (root) {
          x[i] = common && !shortened ? copysign(2 * sqrt(to), w[i])
                                      : w[i] * scale;
          if (name == "gauge" || name == "abs_memory" || name == "abs_slow" ||
              name == "hell_abs") {
            if (name == "gauge" && x[i] < 0)
              m[i] = -m[i];
            x[i] = abs(x[i]);
          }
          if ((name == "clear" || name == "clear_slow") && allow)
            m[i] = 0;
          flips += (old * x[i] < 0);
        } else {
          if (common && !shortened) {
            check(to > 0, "shortened logit hit zero");
            x[i] = log(to);
          } else
            x[i] = w[i];
        }
        p[i] = to;
      }
      ds *= .5;
      if (common) {
        double ee = abs(ds - (*common)[r]);
        row_err = max(row_err, ee);
        missed += ee > 1e-10;
        abs_miss += ee;
      }
      hs = sqrt(.5 * hs);
      hh += hs;
      sum += ds;
      sq += ds * ds;
      maxrow = max(maxrow, ds);
      stalled += ds < 1e-14;
    }
    if (name != "fixed_root" && name.rfind("pool_", 0) != 0 &&
        name.rfind("rotate_", 0) != 0)
      check(row_err < 1e-10, "row TV");
    double got = sum / R;
    got_tv = got;
    got_mae = abs_miss / R;
    got_max = row_err;
    got_misses = missed;
    if (common)
      target = accumulate(common->begin(), common->end(), 0.) / R;
    double sd = sqrt(max(0., sq / R - got * got));
    check(isfinite(loss) && isfinite(got) && isfinite(work),
          "nonfinite in commit");
    logbook << t + 1 << ',' << loss << ',' << rate << ',' << target << ','
            << rawtv << ',' << got << ',' << sd << ',' << maxrow << ','
            << hh / R << ',' << entropy / R << ',' << proposed << ','
            << accepted << ',' << crossmass / R << ',' << crossgain / R << ','
            << raregain / R << ',' << adverse / R << ',' << work << ',' << zero
            << ',' << blocked << ',' << stalled << ',' << flips << ','
            << row_err << ',' << missed << ',' << abs_miss / R << '\n';
    targets.write((char *)&got, 8);
    if (t == S - 1)
      d.write(dir / "T2000.bin", p);
  }
};
