// Exploratory probes only. Never linked into the frozen campaign executable.
#include "basis.h"
#include "branches.h"
#include "direction_controls.h"
#include <iostream>

void compare(const Data &d, const Data &e, const Fit &a, const Moment &shadow,
             int t, ofstream &out, ofstream &bounds, ofstream &factor) {
  State s(d);
  s.p = a.p;
  s.refresh();
  s.l.m = a.m;
  s.l.v = a.v;
  s.r = shadow;
  Proposal q(d);
  q.step(s, t);
  post_factorial(d, e, s, q, a.name, t, factor);
  const double before = loss(e, s.p), lr = .1 * cosfactor(t);
  const double want = q.logits(s, lr);
  const Vec original = q.dl;
  vector<Ray> rays;
  vector<string> names{"logit",      "post",      "post_shuffle", "root_native",
                       "root_match", "root_half", "root_double"};
  vector<double> rates{lr, lr, lr};
  vector<int> crossings{0, 0, 0};
  rays.emplace_back(d, s.p, q.ql, false);
  for (bool shuffle : {false, true}) {
    q.dl = original;
    scale_direction(d, s.p, q.dl, t, shuffle);
    q.logits(s, lr);
    rays.emplace_back(d, s.p, q.ql, false);
  }
  q.dl = original;
  double rate = .03 * cosfactor(t);
  check(abs(q.match(s, want, rate) - want) < 2e-7 * want + 1e-12, "match");
  boundary(d, e, s, q, rate, a.name, t, bounds);
  for (double r : {.6 * cosfactor(t), rate, .5 * rate, 2 * rate}) {
    q.roots(s, r);
    rays.emplace_back(d, s.p, q.qr, false);
    rates.push_back(r);
    int n = 0;
    for (int j = 0; j < s.n; j++)
      n += s.x[j] + r * q.dr[j] < 0;
    crossings.push_back(n);
  }
  Rows common = rays.front().w;
  for (const Ray &ray : rays)
    for (int i = 0; i < R; i++)
      common[i] = min({common[i], ray.cap[i], ray.w[i]});
  check(total(common) > 0, "no comparable rows");
  Vec branch(s.n);
  for (size_t k = 0; k < rays.size(); k++) {
    double err = 0;
    for (int i = 0; i < R; i++) {
      double z = 0, tv = 0;
      for (int j = d.row[i]; j < d.row[i + 1]; j++) {
        branch[j] = s.p[j] + common[i] * rays[k].v[j];
        check(branch[j] >= 0, "negative");
        z += branch[j];
        tv += .5 * abs(branch[j] - s.p[j]);
      }
      check(abs(z - 1) < 1e-10, "simplex");
      err = max(err, abs(tv - common[i]));
    }
    check(err < 1e-10, "row mismatch");
    out << a.name << ',' << t << ',' << names[k] << ',' << rates[k] << ','
        << crossings[k] << ',' << rays[k].sum / R << ',' << total(common) / R
        << ',' << err << ',' << before << ',' << loss(e, branch) << ','
        << continue_loss(d, e, s, branch, t) << '\n';
  }
}

int main(int argc, char **argv) {
  try {
    check(argc == 3, "path and seed required");
    fs::path in(argv[1]);
    string id(argv[2]);
    Data d(in / ("in" + id + ".dat")),
        e = heldout(d, in / ("test" + id + ".dat"));
    ofstream out(in / "probes.csv");
    out << setprecision(17)
        << "teacher,step,arm,rate,proposed_crossings,proposal_tv,common_tv,"
           "max_row_error,before,loss1,loss17\n";
    ofstream factor(in / "factorial.csv");
    factor << setprecision(17)
           << "teacher,step,arm,requested_tv,realized_tv,skipped_share,"
              "allocation_error,extended_rows,max_row_error,loss1,loss17\n";
    ofstream bounds(in / "boundary.csv"), doses(in / "repeated.csv");
    bounds << setprecision(17)
           << "teacher,step,arm,common_tv,max_row_error,loss1,loss17\n";
    doses << setprecision(17)
          << "teacher,step,budget,arm,horizon,path_tv,max_row_error,loss\n";
    for (string name : {"logit", "post"}) {
      Fit a(d, name, in);
      Moment shadow(a.size);
      for (int t = 0; t < S; t++) {
        if (t == 0 || t == 10 || t == 50 || t == 200 || t == 500 || t == 1000 ||
            t == 1500) {
          compare(d, e, a, shadow, t, out, bounds, factor);
          repeated(d, e, a, t, doses);
        }
        a.propose(t);
        for (int j = 0; j < a.size; j++) {
          double z = a.h[j] * sqrt(a.p[j]);
          shadow.m[j] = .9 * shadow.m[j] + (1 - .9) * z;
          shadow.v[j] = .999 * shadow.v[j] + (1 - .999) * z * z;
        }
        a.commit(t);
      }
    }
    out.close();
    factor.close();
    check(bool(factor), "factorial output");
    bounds.close();
    doses.close();
    check(bool(bounds) && bool(doses) && bool(out), "output");
  } catch (const exception &e) {
    cerr << e.what() << '\n';
    return 1;
  }
}
