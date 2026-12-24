// Factorial interventions at shared pre-update states.
#include "base.h"
using Rows = array<double, R>;
double total(const Rows &a) { return accumulate(a.begin(), a.end(), 0.); }
double halfgap(const Rows &a, const Rows &b) {
  double v = 0;
  for (int i = 0; i < R; i++)
    v += abs(a[i] - b[i]);
  return v * .5;
}
double cosfactor(int t) { return .5 * (1 + cos(pi * t / S)); }
Data heldout(const Data &d, fs::path path) {
  Data e = d;
  ifstream in(path, ios::binary);
  e.obs.resize(8193);
  e.actions.resize(8193);
  readarr(in, e.obs);
  readarr(in, e.actions);
  for (int i = 0; i < 8192; i++) {
    int a = e.actions[i], o = e.obs[i], b = e.obs[i + 1];
    int off = e.block[a][o][b];
    check(e.idx.at(off) == (a * N + o * K) * N + b * K, "test support");
    e.offsets[i] = off;
  }
  for (int j = 0; j < 256; j++)
    e.starts[j] = 32 * j;
  return e;
}
double loss(const Data &e, const Vec &p) {
  double bits = 0, ab[2][K];
  for (int t = 0; t < 8192; t++) {
    auto a = ab[t % 2], b = ab[(t + 1) % 2];
    fill_n(b, K, 0.);
    if (t % 32 == 0)
      fill_n(a, K, 1. / K);
    auto z = p.data() + e.offsets[t];
    int k = e.stride[e.actions[t]][e.obs[t]];
    for (int i = 0; i < K; i++)
      for (int j = 0; j < K; j++)
        b[j] += a[i] * z[i * k + j];
    double s = accumulate(b, b + K, 0.);
    check(s > 1e-300 && isfinite(s), "holdout probability");
    bits -= log(s);
    for (int j = 0; j < K; j++)
      b[j] /= s;
  }
  return bits / (8192 * ln2);
}
Vec gradient(const Data &e, const Vec &p) {
  Vec g(p.size()), u(p.size());
  double bits = 0;
  for (int t = 0; t < 4; t++) {
    bits += likelihood(e, p, t, u) * .25;
    for (size_t i = 0; i < p.size(); i++)
      g[i] += u[i] * .25;
  }
  check(abs(bits - loss(e, p)) < 1e-11, "heldout likelihood");
  return g;
}
struct Moment {
  Vec m, v;
  Moment(int n) : m(n), v(n) {}
  inline double update(int i, double z, double b1, double b2) {
    m[i] = .9 * m[i] + (1 - .9) * z;
    v[i] = .999 * v[i] + (1 - .999) * z * z;
    return -(m[i] / b1) / (sqrt(v[i] / b2) + 1e-8);
  }
};
struct State {
  Vec p, x;
  Moment l, r;
  int n;
  State(const Data &d)
      : p(d.p0), x(p.size()), l(p.size()), r(p.size()), n(p.size()) {
    refresh();
  }
  void refresh() {
    for (int i = 0; i < n; i++)
      x[i] = 2 * sqrt(p[i]);
  }
  void load(fs::path f, bool root, Vec &ref, double &rate) {
    ifstream in(f, ios::binary);
    readarr(in, p);
    readarr(in, x);
    auto &a = root ? r : l;
    auto &b = root ? l : r;
    readarr(in, a.m);
    readarr(in, a.v);
    readarr(in, b.m);
    readarr(in, b.v);
    readarr(in, ref);
    in.read((char *)&rate, 8);
    check(bool(in), "checkpoint");
    if (!root)
      refresh();
  }
};
struct Proposal {
  const Data &d;
  int n;
  Vec g, dl, dr, ql, qr;
  Rows use{};
  Proposal(const Data &dd)
      : d(dd), n(d.p0.size()), g(n), dl(n), dr(n), ql(n), qr(n) {}
  void step(State &s, int t, bool fresh = false) {
    likelihood(d, s.p, t, g);
    double b1 = 1 - pow(.9, fresh ? 1 : t + 1),
           b2 = 1 - pow(.999, fresh ? 1 : t + 1);
    if (fresh) {
      s.l = Moment(n);
      s.r = Moment(n);
    }
    for (int r = 0; r < R; r++) {
      int a = d.row[r], b = d.row[r + 1];
      double base = 0, norm = 0;
      for (int i = a; i < b; i++) {
        base += g[i] * s.p[i];
        norm += s.x[i] * s.x[i];
      }
      use[r] = -base;
      for (int i = a; i < b; i++) {
        double h = g[i] - base;
        dl[i] = s.l.update(i, h * s.p[i], b1, b2);
        dr[i] = s.r.update(i, h * (2 * s.x[i] / norm), b1, b2);
      }
    }
  }
  double logits(const State &s, double rate) {
    double dist = 0;
    for (int r = 0; r < R; r++) {
      int a = d.row[r], b = d.row[r + 1];
      double z = 0, top = -INFINITY;
      for (int i = a; i < b; i++) {
        ql[i] = rate * dl[i];
        top = max(top, ql[i]);
      }
      for (int i = a; i < b; i++) {
        ql[i] = s.p[i] * exp(ql[i] - top);
        z += ql[i];
      }
      for (int i = a; i < b; i++) {
        ql[i] /= z;
        dist += abs(ql[i] - s.p[i]);
      }
    }
    return dist * .5;
  }
  double roots(const State &s, double rate) {
    double dist = 0;
    for (int r = 0; r < R; r++) {
      int a = d.row[r], b = d.row[r + 1];
      double z = 0;
      for (int i = a; i < b; i++) {
        double x = s.x[i] + rate * dr[i];
        qr[i] = x * x;
        z += qr[i];
      }
      for (int i = a; i < b; i++) {
        qr[i] /= z;
        dist += abs(qr[i] - s.p[i]);
      }
    }
    return dist * .5;
  }
  double match(const State &s, double target, double &rate) {
    double lo = 0, hi = min(19.2, max(1e-14, rate * 1.12)), dl0 = 0,
           dh = roots(s, hi);
    while (dh < target && hi < 19.2) {
      lo = hi;
      dl0 = dh;
      hi = min(2 * hi, 19.2);
      dh = roots(s, hi);
    }
    double val = dh;
    rate = hi;
    if (dh >= target)
      for (int j = 0; j < 30 && abs(val - target) > target * 1e-7 + 1e-13;
           j++) {
        double u = clamp((target - dl0) / (dh - dl0), .12, .88);
        rate = lo + (hi - lo) * u;
        val = roots(s, rate);
        if (val < target) {
          lo = rate;
          dl0 = val;
        } else {
          hi = rate;
          dh = val;
        }
      }
    return val;
  }
  // Exact tangent vectors in probability space, before TV normalization.
  void tangent(const State &s) {
    for (int r = 0; r < R; r++) {
      int a = d.row[r], b = d.row[r + 1];
      double l = 0, z = 0;
      for (int i = a; i < b; i++) {
        l += s.p[i] * dl[i];
        z += s.x[i] * dr[i] * .5;
      }
      for (int i = a; i < b; i++) {
        ql[i] = s.p[i] * (dl[i] - l);
        qr[i] = s.x[i] * dr[i] * .5 - s.p[i] * z;
      }
    }
  }
};
struct Ray {
  Vec v;
  Rows w{}, cap{};
  double sum = 0;
  Ray(const Data &d, const Vec &p, const Vec &q, bool tangent) : v(q.size()) {
    for (int r = 0; r < R; r++) {
      int a = d.row[r], b = d.row[r + 1];
      double m = 0;
      double drift = 0;
      int largest = a;
      for (int i = a; i < b; i++) {
        v[i] = tangent ? q[i] : q[i] - p[i];
        drift += v[i];
        if (p[i] > p[largest])
          largest = i;
      }
      // The exact row change sums to zero. Remove summation noise before
      // normalizing tiny rays.
      v[largest] -= drift;
      for (int i = a; i < b; i++)
        m += abs(v[i]);
      w[r] = m * .5;
      sum += w[r];
      if (w[r] <= 1e-13) {
        fill(v.begin() + a, v.begin() + b, 0.);
        continue;
      }
      double c = 1;
      for (int i = a; i < b; i++) {
        v[i] /= w[r];
        if (v[i] < 0)
          c = min(c, -p[i] / v[i]);
      }
      cap[r] = c * (1 - 1e-8);
    }
  }
};
Rows prob(Rows w) {
  double s = total(w);
  check(s > 0, "no active rows");
  for (auto &x : w)
    x /= s;
  return w;
}
struct Plan {
  const Data &d;
  const Vec &p;
  Ray l, r;
  Rows cap{}, wl{}, wr{}, al{}, ar{};
  double budget, skipL, skipR;
  Plan(const Data &dd, const State &s, const Proposal &q, double want,
       bool tangent = false)
      : d(dd), p(s.p), l(d, p, q.ql, tangent), r(d, p, q.qr, tangent) {
    for (int j = 0; j < R; j++) {
      cap[j] = min(l.cap[j], r.cap[j]);
      if (cap[j] > 0) {
        wl[j] = l.w[j];
        wr[j] = r.w[j];
      }
    }
    skipL = 1 - total(wl) / l.sum;
    skipR = 1 - total(wr) / r.sum;
    wl = prob(wl);
    wr = prob(wr);
    budget = min(want, .999999 * total(cap));
    check(budget > 0, "zero capacity");
    al = allocate(wl);
    ar = allocate(wr);
  }
  Rows allocate(const Rows &w) const {
    Rows out{};
    double left = budget;
    for (int i = 0; i < R + 1; i++) {
      double sum = 0;
      for (int j = 0; j < R; j++)
        if (cap[j] > 0 && out[j] == 0)
          sum += w[j];
      check(sum > 0, "water fill capacity");
      double k = left / sum;
      int hit = 0;
      for (int j = 0; j < R; j++)
        if (cap[j] > 0 && out[j] == 0 && w[j] * k > cap[j]) {
          out[j] = cap[j];
          left -= cap[j];
          hit++;
        }
      if (!hit) {
        for (int j = 0; j < R; j++)
          if (cap[j] > 0 && out[j] == 0)
            out[j] = k * w[j];
        break;
      }
    }
    check(abs(total(out) - budget) < 1e-10, "water fill total");
    return out;
  }
  Rows permute(const Rows &use, bool sorted) const {
    Rows w = wr;
    for (int a = 0; a < R; a += K) {
      vector<int> v;
      for (int i = a; i < a + K; i++)
        if (cap[i] > 0)
          v.push_back(i);
      if (sorted)
        stable_sort(v.begin(), v.end(),
                    [&](int x, int y) { return use[x] < use[y]; });
      int n = sorted ? 4 : K;
      for (int i = 0; i < (int)v.size(); i += n) {
        int stop = min(i + n, (int)v.size());
        for (int k = i; k < stop; k++)
          w[v[k]] = wr[v[k + 1 == stop ? i : k + 1]];
      }
    }
    return w;
  }
  double apply(Vec &out, const Rows &amount, const Ray &ray,
               double f = 1) const {
    double worst = 0;
    for (int j = 0; j < R; j++) {
      double tv = 0, z = 0;
      for (int i = d.row[j]; i < d.row[j + 1]; i++) {
        double x = p[i] + amount[j] * f * ray.v[i];
        check(x >= 0 && isfinite(x), "negative p");
        out[i] = x;
        tv += abs(x - p[i]);
        z += x;
      }
      check(abs(z - 1) < 1e-10, "row sum");
      worst = max(worst, abs(.5 * tv - f * amount[j]));
      // Correct rounding drift only. Recheck final displacement when
      // re-normalizing.
      if (abs(z - 1) > 2e-15) {
        tv = 0;
        for (int i = d.row[j]; i < d.row[j + 1]; i++) {
          out[i] /= z;
          tv += abs(out[i] - p[i]);
        }
        worst = max(worst, abs(.5 * tv - f * amount[j]));
      }
    }
    check(worst < 1e-10, "row TV");
    return worst;
  }
  double predict(const Rows &amount, const Ray &ray, const Vec &testg) const {
    double gain = 0;
    for (int j = 0; j < R; j++) {
      double z = 0;
      for (int i = d.row[j]; i < d.row[j + 1]; i++)
        z += testg[i] * ray.v[i];
      gain -= amount[j] * z;
    }
    return gain;
  }
};
double continue_loss(const Data &d, const Data &e, const State &s, Vec p,
                     int t) {
  Moment m = s.l;
  Vec g(p.size());
  for (int k = t + 1; k <= t + 16; k++) {
    likelihood(d, p, k, g);
    double b1 = 1 - pow(.9, k + 1), b2 = 1 - pow(.999, k + 1);
    for (int r = 0; r < R; r++) {
      int a = d.row[r], b = d.row[r + 1];
      double base = 0, z = 0;
      for (int i = a; i < b; i++)
        base += g[i] * p[i];
      for (int i = a; i < b; i++) {
        double u = m.update(i, (g[i] - base) * p[i], b1, b2);
        p[i] *= exp(.1 * cosfactor(k) * u);
        z += p[i];
      }
      for (int i = a; i < b; i++)
        p[i] /= z;
    }
  }
  return loss(e, p);
}
void test(const Data &d, const Data &e, fs::path root) {
  ofstream f(root / "probes.csv");
  f << setprecision(17)
    << "teacher,t,history,A,D,no_update,post,after16_none,after16,raw_tv,real_"
       "tv,share_lost_L,share_lost_R,allocation_gap,actual_gap,distortion_L,"
       "distortion_R,raw_linear_gain,feasible_linear_gain,fd_gain,row_error,"
       "teacher_error,root_proposal_tv,active,centered_gain,weight_"
       "distortion\n";
  const int n = d.p0.size();
  for (bool root_teacher : {false, true})
    for (int t : {0, 10, 50, 200, 500, 1000, 1500}) {
      string teacher = root_teacher ? "root_matched" : "logit";
      State initial(d);
      Vec ref(n), post(n);
      double step_rate;
      initial.load(root / teacher / ("state" + to_string(t) + ".bin"),
                   root_teacher, ref, step_rate);
      double before = loss(e, initial.p);
      auto testg = gradient(e, initial.p);
      double no16 = 0, teacherErr = 0;
      for (string history : {"warm", "reset", "native", "tangent"}) {
        State s = initial;
        Proposal q(d);
        q.step(s, t, history == "reset");
        double want = q.logits(s, .1 * cosfactor(t)), rate = .03 * cosfactor(t);
        if (history == "warm") {
          if (root_teacher)
            q.roots(s, step_rate);
          auto &v = root_teacher ? q.qr : q.ql;
          for (int i = 0; i < n; i++)
            teacherErr = max(teacherErr, abs(v[i] - ref[i]));
          check(teacherErr < 1e-10, "teacher prediction");
          no16 = continue_loss(d, e, s, s.p, t);
        }
        if (history == "native")
          q.roots(s, .6 * cosfactor(t));
        else if (history == "tangent")
          q.tangent(s);
        else
          q.match(s, want, rate);
        Plan plan(d, s, q, want, history == "tangent");
        auto &u = plan;
        int active = count_if(u.cap.begin(), u.cap.end(),
                              [](double x) { return x > 0; });
        for (char a : string(history == "warm" ? "LRPV" : "LR")) {
          Rows w = a == 'L'   ? u.wl
                   : a == 'R' ? u.wr
                              : u.permute(q.use, a == 'V');
          Rows b = u.allocate(w);
          for (char di : string("LR")) {
            auto &ray = di == 'R' ? u.r : u.l;
            double rowErr = u.apply(post, b, ray);
            double after = loss(e, post),
                   plus =
                       history == "warm" ? continue_loss(d, e, s, post, t) : 0;
            double lin = u.predict(b, ray, testg);
            double orig = u.predict(w, ray, testg) * u.budget;
            double center = 0; // realized gain on the proposal batch
            Vec scratch(n);
            if (history == "warm")
              center = likelihood(d, s.p, t, scratch) -
                       likelihood(d, post, t, scratch);
            double fd = 0;
            if (history == "warm") {
              u.apply(post, b, ray, 1e-5);
              fd = (before - loss(e, post)) * 1e5;
            }
            f << (root_teacher ? 'R' : 'L') << ',' << t << ',' << history << ','
              << a << ',' << di << ',' << before << ',' << after << ',';
            if (history == "warm")
              f << no16 << ',' << plus;
            else
              f << ',';
            f << ',' << want / R << ',' << u.budget / R << ',' << u.skipL << ','
              << u.skipR << ',' << halfgap(u.wl, u.wr) << ','
              << halfgap(u.al, u.ar) / u.budget << ','
              << halfgap(prob(u.al), u.wl) << ',' << halfgap(prob(u.ar), u.wr)
              << ',' << orig << ',' << lin << ',';
            if (history == "warm")
              f << fd;
            f << ',' << rowErr << ',' << teacherErr << ',' << u.r.sum / R << ','
              << active << ',';
            if (history == "warm")
              f << center;
            f << ',' << halfgap(prob(b), w) << '\n';
          }
        }
      }
      f.flush();
    }
}
void policy(const Data &d, fs::path root, string code) {
  bool reflect = code.size() > 2 && code[2] == 'F';
  State s(d);
  Proposal q(d);
  Vec budget(S), post(s.n);
  ifstream donor(root / "logit" / "budget.bin", ios::binary);
  readarr(donor, budget);
  auto dir = root / code;
  fs::create_directories(dir);
  ofstream f(dir / "policy.csv");
  f << setprecision(15)
    << "t,budget,reached,donor_gap,actual_gap,distortion,skipped,row_err,"
       "crossings,local_L,local_R,root_rate\n";
  double rate = .03;
  for (int t = 0; t < S; t++) {
    q.step(s, t);
    double l = q.logits(s, .1 * cosfactor(t));
    double rr = q.match(s, l, rate);
    Plan plan(d, s, q, budget[t] * R);
    auto &b = code[0] == 'L' ? plan.al : plan.ar;
    auto &ray = code[1] == 'L' ? plan.l : plan.r;
    double err = plan.apply(post, b, ray);
    int flips = 0;
    for (int i = 0; i < s.n; i++)
      if (s.x[i] + rate * q.dr[i] < 0) {
        if (reflect)
          s.r.m[i] = -s.r.m[i];
        flips++;
      }
    f << t + 1 << ',' << budget[t] << ',' << plan.budget / R << ','
      << halfgap(plan.wl, plan.wr) << ','
      << halfgap(plan.al, plan.ar) / plan.budget << ','
      << halfgap(prob(b), code[0] == 'L' ? plan.wl : plan.wr) << ','
      << max(plan.skipL, plan.skipR) << ',' << err << ',' << flips << ','
      << l / R << ',' << rr / R << ',' << rate << '\n';
    s.p.swap(post);
    s.refresh();
  }
  d.write(dir / "T2000.bin", s.p);
}
#include "prospective.h"
int branch_entry(int argc, char **argv) {
  try {
    check(argc == 5, "args");
    string id = argv[3], mode = argv[4];
    auto in = fs::path(argv[1]), root = fs::path(argv[2]) / id;
    Data d(in / ("in" + id + ".dat"));
    if (mode == "probes") {
      Data e = heldout(d, in / ("test" + id + ".dat"));
      test(d, e, root);
      prospective(d, e, root);
    } else {
      check((mode.size() == 2 || mode.size() == 3) &&
                (mode[0] == 'R' || mode[0] == 'L') &&
                (mode[1] == 'R' || mode[1] == 'L'),
            "code");
      policy(d, root, mode);
    }
  } catch (const exception &e) {
    cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
