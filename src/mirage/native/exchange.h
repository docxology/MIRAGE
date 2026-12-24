
int exchange_entry(int argc, char **argv) {
  try {
    string id = argv[3];
    auto in = fs::path(argv[1]), root = fs::path(argv[2]) / id;
    Data d(in / ("in" + id + ".dat")),
        e = heldout(d, in / ("test" + id + ".dat"));
    ofstream f(root / "exchange.csv");
    f << setprecision(17)
      << "teacher,t,group,pairs,swapped,changed_tv,mean_usage_gap,max_pair_"
         "error,adv_L,adv_R,adv,status\n";
    for (bool teacher : {false, true})
      for (int t : {10, 50, 200, 500, 1000, 1500}) {
        State s(d);
        Vec ref(s.n), post(s.n);
        double tr;
        s.load(root / (teacher ? "root_matched" : "logit") /
                   ("state" + to_string(t) + ".bin"),
               teacher, ref, tr);
        Proposal q(d);
        q.step(s, t);
        double want = q.logits(s, .1 * cosfactor(t)), rate = .03 * cosfactor(t);
        q.match(s, want, rate);
        Plan u(d, s, q, want);
        u.apply(post, u.ar, u.l);
        double bl = loss(e, post);
        u.apply(post, u.ar, u.r);
        double br = loss(e, post);
        for (bool sortuse : {true, false}) {
          Rows b = u.ar;
          int n = 0, hits = 0;
          double maxerr = 0, du = 0;
          for (int j = 0; j < R; j += K) {
            vector<int> v;
            for (int i = j; i < j + K; i++)
              if (u.cap[i] > 0)
                v.push_back(i);
            if (sortuse)
              stable_sort(v.begin(), v.end(),
                          [&](int x, int y) { return q.use[x] < q.use[y]; });
            for (int k = 0; k + 1 < (int)v.size(); k += 2) {
              int x = v[k], y = v[k + 1];
              n++;
              if (b[x] <= u.cap[y] && b[y] <= u.cap[x]) {
                du += abs(q.use[x] - q.use[y]);
                hits++;
                swap(b[x], b[y]);
              }
              maxerr = max(maxerr, abs((b[x] + b[y]) - (u.ar[x] + u.ar[y])));
            }
          }
          auto a1 = u.ar, b1 = b;
          sort(a1.begin(), a1.end());
          sort(b1.begin(), b1.end());
          check(a1 == b1 && maxerr < 1e-14, "permutation");
          const double moved = halfgap(b, u.ar) / u.budget;
          check(isfinite(moved) && (hits || moved == 0), "exchange distance");
          f << (teacher ? 'R' : 'L') << ',' << t << ','
            << (sortuse ? "usage" : "index") << ',' << n << ',' << hits << ','
            << moved << ',';
          if (hits)
            f << du / hits;
          f << ',' << maxerr << ',';
          if (moved == 0) {
            // No intervention took place. Preserve the risk set, never impute an effect.
            f << ",,," << (!n ? "no_candidates"
                                : !hits ? "no_feasible_swap" : "equal_budgets")
              << '\n';
            continue;
          }
          u.apply(post, b, u.l);
          double dl = loss(e, post) - bl;
          u.apply(post, b, u.r);
          double dr = loss(e, post) - br;
          f << dl << ',' << dr << ',' << (dl + dr) * .5 << ",estimated\n";
        }
      }
  } catch (const exception &e) {
    cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
