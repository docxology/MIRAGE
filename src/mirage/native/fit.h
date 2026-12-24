#include "basis.h"
int fit_entry(int argc, char **argv) {
  try {
    check(argc >= 5, "arguments");
    int seed = stoi(argv[3]);
    string arm = argv[4];
    const vector<string> allowed = {"eg",
                                    "em",
                                    "post",
                                    "post_unit",
                                    "post_shuffle",
                                    "post_match",
                                    "post_shuffle_match",
                                    "root",
                                    "logit",
                                    "guard",
                                    "veto",
                                    "guard_early",
                                    "guard_late",
                                    "clear",
                                    "abs_memory",
                                    "gauge",
                                    "root_matched",
                                    "logit_matched",
                                    "guard_matched",
                                    "pair_guard",
                                    "pair_logit",
                                    "guard_slow",
                                    "veto_slow",
                                    "clear_slow",
                                    "abs_slow",
                                    "rare_guard",
                                    "common_guard",
                                    "rate_pair_logit",
                                    "rate_pair_guard",
                                    "fixed",
                                    "hell_root",
                                    "hell_guard",
                                    "hell_veto",
                                    "hell_abs",
                                    "half_root",
                                    "half_logit",
                                    "twice_root",
                                    "twice_logit",
                                    "p_signal_root",
                                    "p_signal_guard",
                                    "sqrt_signal_logit",
                                    "rotate_root",
                                    "rotate_logit",
                                    "pool_root",
                                    "pool_logit",
                                    "eps12_root",
                                    "eps12_logit",
                                    "eps12_p_signal_root",
                                    "eps12_sqrt_signal_logit",
                                    "eps300_root",
                                    "eps300_logit",
                                    "eps300_p_signal_root",
                                    "eps300_sqrt_signal_logit"};
    check(find(allowed.begin(), allowed.end(), arm) != allowed.end(),
          "unknown arm");
    int count = argc > 5 ? stoi(argv[5]) : S;
    Data D(fs::path(argv[1]) / ("in" + to_string(seed) + ".dat"));
    fs::path root = fs::path(argv[2]) / to_string(seed);
    if (arm.rfind("pool_", 0) == 0 || arm.rfind("rotate_", 0) == 0) {
      bool pool = arm.rfind("pool_", 0) == 0;
      Fit a(D, arm, root, "logit");
      for (int i = 0; i < count; i++) {
        a.propose(i);
        array<double, R> common;
        for (int j = 0; j < R; j += K) {
          double u = accumulate(a.tv.begin() + j, a.tv.begin() + j + K, 0.) / K;
          for (int k = 0; k < K; k++)
            common[j + k] = pool ? u : a.tv[j + (k + 1) % K];
        }
        a.shorten(common, true);
        a.commit(i, &common);
      }
    } else if (arm == "rate_pair_logit" || arm == "rate_pair_guard" ||
               arm == "fixed") {
      bool lg = arm == "rate_pair_logit", fixed = arm == "fixed";
      Fit a(D,
            fixed ? "fixed_root"
            : lg  ? "rate_root_vs_logit"
                  : "rate_root_vs_guard",
            root),
          b(D,
            fixed ? "fixed_logit"
            : lg  ? "rate_logit"
                  : "rate_guard",
            root);
      for (int i = 0; i < count; i++) {
        a.propose(i);
        b.propose(i);
        array<double, R> common;
        for (int j = 0; j < R; j++)
          common[j] = fixed ? b.tv[j] : min(a.tv[j], b.tv[j]);
        a.shorten(common, fixed);
        b.shorten(common, false);
        a.commit(i, &common);
        b.commit(i, &common);
      }
    } else if (arm == "pair_logit" || arm == "pair_guard") {
      bool logit = arm == "pair_logit";
      Fit a(D, logit ? "root_vs_logit" : "root_vs_guard", root),
          b(D, logit ? "row_logit" : "row_guard", root);
      for (int i = 0; i < count; i++) {
        a.propose(i);
        b.propose(i);
        array<double, R> common;
        for (int j = 0; j < R; j++)
          common[j] = min(a.tv[j], b.tv[j]);
        a.commit(i, &common);
        b.commit(i, &common);
      }
    } else {
      string donor =
          (arm == "post_match" || arm == "post_shuffle_match" ||
           arm.rfind("eps", 0) == 0 || arm.find("_signal_") != string::npos ||
           arm.rfind("hell_", 0) == 0 || arm.rfind("twice_", 0) == 0 ||
           arm.rfind("half_", 0) == 0 || arm == "root_matched" ||
           arm == "guard_slow" || arm == "veto_slow" || arm == "clear_slow" ||
           arm == "abs_slow")
              ? "logit"
          : (arm == "logit_matched" || arm == "guard_matched") ? "root"
                                                               : "";
      Fit a(D, arm, root, donor);
      if (arm == "root_matched" || arm == "logit") {
        Vec shadow_m(a.size), shadow_v(a.size);
        for (int t = 0; t < count; t++) {
          bool save = t == 0 || t == 10 || t == 50 || t == 200 || t == 500 ||
                      t == 1000 || t == 1500;
          ofstream f;
          fs::path destination, pending;
          auto write = [&](const Vec &v) {
            f.write((const char *)v.data(), 8 * v.size());
            check(bool(f), "checkpoint");
          };
          if (save) {
            // A numerical failure in propose() must not publish a partial parent.
            destination = a.dir / ("state" + to_string(t) + ".bin");
            pending = destination;
            pending += ".part";
            f.open(pending, ios::binary | ios::trunc);
            write(a.p);
            write(a.x);
            write(a.m);
            write(a.v);
            write(shadow_m);
            write(shadow_v);
          }
          a.propose(t);
          for (int j = 0; j < a.size; j++) {
            double z = a.h[j] * (a.root ? a.p[j] : sqrt(a.p[j]));
            shadow_m[j] = .9 * shadow_m[j] + (1 - .9) * z;
            shadow_v[j] = .999 * shadow_v[j] + (1 - .999) * z * z;
          }
          if (save) {
            write(a.q);
            f.write((const char *)&a.rate, 8);
            f.close();
            check(bool(f), "checkpoint");
            fs::rename(pending, destination);
          }
          a.commit(t);
        }
      } else
        for (int i = 0; i < count; i++)
          a.propose(i), a.commit(i);
    }
    return 0;
  } catch (const exception &e) {
    cerr << e.what() << '\n';
    return 1;
  }
}
