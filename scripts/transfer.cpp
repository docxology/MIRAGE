// Supplemental prefix experiment. Built independently of the frozen CLI.
#include "basis.h"
#include "branches.h"
#include <memory>

struct Track {
  string arm;
  Fit fit;
  double moved = 0, requested = 0, lost = 0, worst = 0;
  long long limited = 0, extended = 0, crossed = 0;
  Track(const Data &d, const fs::path &path, string name, string model)
      : arm(name), fit(d, model, path / name) {}
  // Post-moment scaling with each current learner's own logit TV as target.
  void restore(int t, bool shuffle) {
    auto &f = fit;
    f.propose(t);
    Rows native = f.tv;
    scale_direction(f.d, f.p, f.delta, t, shuffle);
    f.trial(f.rate);
    Ray ray(f.d, f.p, f.q, false);
    for (int i = 0; i < R; i++) {
      double amount = min(native[i], ray.cap[i]);
      limited += native[i] > amount + 1e-12;
      extended += amount > ray.w[i] + 1e-12;
      lost += (native[i] - amount) / R;
      double z = 0, tv = 0;
      for (int j = f.d.row[i]; j < f.d.row[i + 1]; j++) {
        double p = f.p[j] + amount * ray.v[j];
        check(isfinite(p) && p > 0, "restore positive");
        z += p;
        f.q[j] = p;
        f.w[j] = log(p);
        tv += .5 * abs(p - f.p[j]);
      }
      check(abs(z - 1) < 1e-10, "restored simplex");
      worst = max(worst, abs(tv - amount));
    }
  }
  void apply(int t, Rows *common = nullptr) {
    requested += fit.rawtv;
    fit.commit(t, common);
    moved += fit.got_tv;
    worst = max(worst, fit.got_max);
    check(worst < 1e-10, "row error");
  }
  void save(const Data &e, const Data &blind, int h, const fs::path &path,
            ofstream &stream) {
    auto &d = fit.d;
    check(moved > 0 && requested > 0, "empty budget");
    if (h == 200)
      d.write(path / (arm + ".bin"), fit.p);
    stream << arm << ',' << h << ',' << loss(e, fit.p) << ','
           << loss(blind, fit.p) << ',' << moved << ',' << requested << ','
           << lost << ',' << worst << ',' << limited << ',' << extended << ','
           << crossed << ',' << R << '\n';
  }
};

int main(int argc, char **argv) {
  try {
    check(argc == 3, "folder and seed");
    fs::path path = argv[1];
    string id = argv[2];
    Data d(path / ("in" + id + ".dat"));
    Data e = heldout(d, path / ("test" + id + ".dat")),
         blind = heldout(d, path / "replicate.dat");
    ofstream stream(path / "transfer.csv");
    stream << setprecision(17)
           << "arm,horizon,bits,replicate_bits,path_tv,requested_tv,cap_loss,"
              "row_error,limited,extended,crossings,rows\n";
    for (string name : {"logit", "post", "post_shuffle", "root", "veto",
                        "restore", "restore_shuffle"}) {
      bool restore = name.find("restore") == 0;
      Track stage(d, path, name, restore ? "logit" : name);
      for (int t = 0; t < 200; t++) {
        if (restore)
          stage.restore(t, name == "restore_shuffle");
        else
          stage.fit.propose(t);
        if (stage.fit.root) {
          for (int j = 0; j < stage.fit.size; j++)
            stage.crossed += stage.fit.x[j] * stage.fit.w[j] < 0;
        }
        stage.apply(t);
        if (t == 64 || t == 199)
          stage.save(e, blind, t + 1, path, stream);
      }
    }
    Track l(d, path, "shared_logit", "logit"),
        p(d, path, "shared_post", "post"),
        q(d, path, "shared_shuffle", "post_shuffle");
    for (int t = 0; t < 200; t++) {
      for (auto a : {&l, &p, &q})
        a->fit.propose(t);
      Rows common;
      for (int i = 0; i < R; i++)
        common[i] = min({l.fit.tv[i], p.fit.tv[i], q.fit.tv[i]});
      for (auto a : {&l, &p, &q}) {
        a->apply(t, &common);
        if (t == 64 || t == 199)
          a->save(e, blind, t + 1, path, stream);
      }
    }
    stream.close();
    check(bool(stream), "write failure");
  } catch (const exception &e) {
    cerr << e.what() << '\n';
    return 1;
  }
}
