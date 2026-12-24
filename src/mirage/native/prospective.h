// Compare finite directions at identical logit-teacher states. The positive
// root shadow on this path has the same moments as sqrt(p)*h on logits.
void prospective(const Data &d, const Data &e, const fs::path &root) {
  ofstream f(root / "prospective.csv");
  f << setprecision(17)
    << "step,arm,before,after,requested,realized,row_error\n";
  for (int t : {0, 10, 50, 200, 500, 1000, 1500}) {
    State s(d);
    Vec ref(s.n), post(s.n);
    double rate;
    s.load(root / "logit" / ("state" + to_string(t) + ".bin"), false, ref,
           rate);
    Proposal q(d);
    q.step(s, t);
    double before = loss(e, s.p);
    Vec dl = q.dl;
    vector<Ray> rays;
    const vector<string> names = {"logit", "post", "post_shuffle",
                                  "sqrt_signal_logit", "root"};
    for (auto &name : names) {
      q.dl = dl;
      if (name == "root") {
        q.roots(s, .6 * cosfactor(t));
        rays.emplace_back(d, s.p, q.qr, false);
        continue;
      }
      if (name == "sqrt_signal_logit")
        q.dl = q.dr;
      if (name == "post" || name == "post_shuffle")
        scale_direction(d, s.p, q.dl, t, name == "post_shuffle");
      q.logits(s, .1 * cosfactor(t));
      rays.emplace_back(d, s.p, q.ql, false);
    }
    Rows common = rays.front().w;
    for (const Ray &ray : rays)
      for (int i = 0; i < R; i++)
        common[i] = min({common[i], ray.cap[i], ray.w[i]});
    for (size_t k = 0; k < rays.size(); k++) {
      double err = 0;
      for (int i = 0; i < R; i++) {
        double tv = 0;
        for (int j = d.row[i]; j < d.row[i + 1]; j++) {
          post[j] = s.p[j] + common[i] * rays[k].v[j];
          check(post[j] >= 0, "negative branch");
          tv += abs(post[j] - s.p[j]) * .5;
        }
        err = max(err, abs(tv - common[i]));
      }
      check(err < 1e-10, "post row TV");
      f << t << ',' << names[k] << ',' << before << ',' << loss(e, post) << ','
        << rays.front().sum / R << ',' << total(common) / R << ',' << err
        << '\n';
    }
  }
}
