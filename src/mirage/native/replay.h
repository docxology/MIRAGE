#include "basis.h"
#include <random>
using Row = array<double, R>;
#include "align.h"
double meanTV(const Row &v) { return accumulate(v.begin(), v.end(), 0.) / R; }
void normalize(Row &v, double target) {
  double m = meanTV(v);
  check(m > 0 && isfinite(m), "budget");
  if (m != target)
    for (auto &x : v)
      x *= target / m;
}
double gap(const Row &x, const Row &y) {
  double a = 0;
  for (int j = 0; j < R; j++)
    a += abs(x[j] - y[j]);
  return a / (2 * R * meanTV(y));
}
void writeRow(ofstream &f, const Row &v) {
  f.write((const char *)v.data(), sizeof(Row));
  check(bool(f), "write tape");
}
vector<Row> loadTape(const fs::path &f) {
  vector<Row> tape(S);
  ifstream in(f, ios::binary);
  readarr(in, tape);
  return tape;
}
void donor(const Data &D, const fs::path &root) {
  Fit d(D, "fixed_logit", root / "donor");
  ofstream tape(root / "donor" / "tape.bin", ios::binary);
  for (int t = 0; t < S; t++) {
    d.propose(t);
    writeRow(tape, d.tv);
    d.commit(t);
  }
  D.write(root / "donor" / "T2000.bin", d.p);
}
// Shadow update on the recipient. a.h is the centered probability gradient,
// identical in the two charts.
void prepareR(Fit &b, const Fit &a, int t) {
  b.p = a.p;
  for (int j = 0; j < a.size; j++) {
    b.x[j] = log(a.p[j]);
    b.g[j] = a.h[j] * a.p[j];
  }
  b.nominal = .1 * .5 * (1 + cos(pi * t / S));
}
void remember(Fit &b, int t) {
  const double b1 = 1 - pow(.9, t + 1), b2 = 1 - pow(.999, t + 1);
  for (int j = 0; j < b.size; j++) {
    double z = b.g[j];
    b.m[j] = .9 * b.m[j] + (1 - .9) * z;
    b.v[j] = .999 * b.v[j] + (1 - .999) * z * z;
    b.delta[j] = -(b.m[j] / b1) / (sqrt(b.v[j] / b2) + 1e-8);
  }
}
void simulate(const Data &D, const fs::path &root, const string &run, int id,
              const fs::path &inputs, int alignment_id) {
  fs::path dir = root / run;
  const bool repair = run.substr(0, 4) == "fix_";
  const string arm = repair ? run.substr(4) : run;

  if (arm == "donor") {
    donor(D, root);
    return;
  }
  auto donorTape = loadTape(root / "donor" / "tape.bin");
  Fit a(D, "fixed_root", dir), b(D, "fixed_logit", dir);
  ofstream changes;
  if (repair) {
    changes.open(dir / "changes.csv");
    changes << setprecision(17) << "step,target,shortfall,shift\n";
  }
  ofstream live, book(dir / "measures.csv");
  if (arm == "RRR")
    live.open(dir / "tape.bin", ios::binary);
  book << setprecision(17)
       << "step,target,requested,got,mae,maxerr,misses,redistribution,loss\n";
#include "init.inc"
  for (int t = 0; t < S; t++) {
    a.propose(t);
    const Row &don = donorTape[t];
    double target = meanTV(don);
    Row x = don;
    if (arm == "RRR") {
      prepareR(b, a, t);
      remember(b, t);
      b.trial(b.nominal);
      x = b.tv;
      normalize(x, target);
      writeRow(live, x);
    } else if (arm != "DDD") {
#include "choose.inc"
    }
    check(abs(meanTV(x) - target) < 1e-12, "wrong total");
    a.shorten(x, true);
#include "repair.inc"
    a.commit(t, &x);
    book << t + 1 << ',' << target << ',' << a.target << ',' << a.got_tv << ','
         << a.got_mae << ',' << a.got_max << ',' << a.got_misses << ','
         << gap(x, don) << ',' << a.loss << '\n';
  }
  D.write(dir / "T2000.bin", a.p);
}
int replay_entry(int argc, char **argv) {
  try {
    check(argc == 7, "arguments");
    int id = stoi(argv[3]);
    Data D(fs::path(argv[1]) / ("in" + to_string(id) + ".dat"));
    simulate(D, fs::path(argv[2]) / to_string(id), argv[4], id, argv[1],stoi(argv[6]));
    return 0;
  } catch (const exception &e) {
    cerr << e.what() << endl;
    return 1;
  }
}
