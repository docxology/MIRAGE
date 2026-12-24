// Pairwise movement control. Commit each learner's finite proposal in its own
// relative proportions at the smaller of the two per-update aggregate TVs.
#include "basis.h"
#include "branches.h"
int main(int argc, char **argv) {
  check(argc == 3, "case folder and seed required");
  fs::path path(argv[1]);
  string seed(argv[2]);
  Data d(path / ("in" + seed + ".dat")),
      primary = heldout(d, path / ("test" + seed + ".dat")),
      replica = heldout(d, path / "replica.dat");
  Fit a(d, "logit", path), b(d, "post", path);
  double worst = 0, row_error = 0, path_a = 0, path_b = 0, req_a = 0, req_b = 0,
         prescribed = 0;
  int post_lower = 0, logit_lower = 0, equal = 0;
  auto step = [&](Fit &f, int t, double target) {
    double offered = total(f.tv);
    check(offered > 0 && target <= offered && target > 0, "invalid TV target");
    Rows by_row;
    for (int r = 0; r < R; ++r)
      by_row[r] = f.tv[r] * (target / offered);
    f.commit(t, &by_row);
    row_error = max(row_error, f.got_max);
    worst = max(worst, abs(f.got_tv - target / R));
  };
  for (int t = 0; t < 200; t++) {
    a.propose(t);
    b.propose(t);
    double x = total(a.tv), y = total(b.tv), target = min(x, y);
    req_a += x / R;
    req_b += y / R;
    prescribed += target / R;
    if (y < x)
      post_lower++;
    else if (y > x)
      logit_lower++;
    else
      equal++;
    step(a, t, target);
    step(b, t, target);
    path_a += a.got_tv;
    path_b += b.got_tv;
    worst = max(worst, abs(a.got_tv - b.got_tv));
    check(worst < 1e-10 && row_error < 1e-10, "movement mismatch");
    if (t == 64 || t == 199) {
      int h = t + 1;
      cout << setprecision(17) << h << "," << M << "," << R << "," << a.size
           << "," << req_a << "," << req_b << "," << prescribed << "," << path_a
           << "," << path_b << "," << worst << "," << row_error << ","
           << post_lower << "," << logit_lower << "," << equal;
      for (auto f : {&a, &b}) {
        d.write(path / (f->name + to_string(h) + ".bin"), f->p);
        cout << "," << loss(primary, f->p) << "," << loss(replica, f->p);
      }
      cout << endl;
    }
  }
}
