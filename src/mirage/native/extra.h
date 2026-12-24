
double rootFollow(const Data &d, const Data &e, const State &s, Vec p, int t,
                  const Vec &rates) {
  Moment m = s.r;
  Vec g(p.size()), x(p.size());
  for (int i = 0; i < s.n; i++)
    x[i] = copysign(2 * sqrt(p[i]), s.x[i]);
  for (int k = t + 1; k <= t + 16; k++) {
    likelihood(d, p, k, g);
    double b1 = 1 - pow(.9, k + 1), b2 = 1 - pow(.999, k + 1);
    for (int r = 0; r < R; r++) {
      int a = d.row[r], b = d.row[r + 1];
      double base = 0, z = 0;
      for (int i = a; i < b; i++)
        base += g[i] * p[i];
      for (int i = a; i < b; i++) {
        double u = m.update(i, (g[i] - base) * x[i] * .5, b1, b2);
        x[i] += rates[k] * u;
        z += x[i] * x[i];
      }
      double c = 2 / sqrt(z);
      for (int i = a; i < b; i++) {
        p[i] = x[i] * x[i] / z;
        x[i] *= c;
      }
    }
  }
  return loss(e, p);
}
int extra_entry(int argc, char **argv) {
  try {
    string id = argv[3];
    auto in = fs::path(argv[1]), root = fs::path(argv[2]) / id;
    Data d(in / ("in" + id + ".dat")),
        e = heldout(d, in / ("test" + id + ".dat"));
    Vec rates(S);
    ifstream rateFile(root / "root_matched" / "steps.csv");
    string line;
    check(bool(getline(rateFile, line)) &&
              line.rfind("step,loss_pre,rate,", 0) == 0, "root rates");
    for (int k = 0; k < S; k++) {
      check(bool(getline(rateFile, line)) &&
                line.rfind(to_string(k + 1) + ",", 0) == 0, "root rates");
      auto pos = line.find(',', line.find(',') + 1);
      check(pos != string::npos, "root rates");
      auto end = line.find(',', pos + 1);
      check(end != string::npos && end > pos + 1, "root rates");
      size_t used = 0;
      rates[k] = stod(line.substr(pos + 1, end - pos - 1), &used);
      // A matched step can deliberately choose zero as its closest feasible rate.
      check(used == end - pos - 1 && isfinite(rates[k]) && rates[k] >= 0,
            "root rates");
    }
    check(!getline(rateFile, line), "root rates");
    ofstream f(root / "extra.csv");
    f << setprecision(17)
      << "teacher,t,scale,A,D,tv,base,after,root_skip,root_after,distort_L,"
         "distort_R,gap,linear,fd6,fd7\n";
    for (bool root_teacher : {false, true})
      for (int t : {10, 50, 200, 500, 1000, 1500}) {
        State s(d);
        Vec ref(s.n), post(s.n);
        double tr;
        s.load(root / (root_teacher ? "root_matched" : "logit") /
                   ("state" + to_string(t) + ".bin"),
               root_teacher, ref, tr);
        auto tg = gradient(e, s.p);
        double before = loss(e, s.p);
        Proposal q(d);
        q.step(s, t);
        double want = q.logits(s, .1 * cosfactor(t)), rate = .03 * cosfactor(t);
        q.match(s, want, rate);
        double no = rootFollow(d, e, s, s.p, t, rates);
        for (double scale : {1., .125, .01, .001}) {
          Plan u(d, s, q, want * scale);
          for (char a : string("LR"))
            for (char di : string("LR")) {
              auto &b = a == 'R' ? u.ar : u.al;
              auto &ray = di == 'R' ? u.r : u.l;
              u.apply(post, b, ray);
              double after = loss(e, post);
              f << (root_teacher ? 'R' : 'L') << ',' << t << ',' << scale << ','
                << a << ',' << di << ',' << u.budget / R << ',' << before << ','
                << after << ',';
              if (scale == 1)
                f << no << ',' << rootFollow(d, e, s, post, t, rates);
              else
                f << ',';
              f << ',' << halfgap(prob(u.al), u.wl) << ','
                << halfgap(prob(u.ar), u.wr) << ','
                << halfgap(u.al, u.ar) / u.budget << ','
                << u.predict(b, ray, tg) << ',';
              if (scale == 1) {
                u.apply(post, b, ray, 1e-6);
                f << (before - loss(e, post)) * 1e6 << ',';
                u.apply(post, b, ray, 1e-7);
                f << (before - loss(e, post)) * 1e7;
              } else
                f << ',';
              f << '\n';
            }
        }
      }
  } catch (const exception &e) {
    cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
