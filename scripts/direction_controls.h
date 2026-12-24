// Additional falsification tests. Kept outside the numerical campaign.
double deposit(const Data &d, Vec &p, const Ray &ray, const Rows &budget) {
  double err = 0;
  for (int r = 0; r < R; r++) {
    double tv = 0, z = 0;
    for (int j = d.row[r]; j < d.row[r + 1]; j++) {
      double old = p[j];
      p[j] += budget[r] * ray.v[j];
      check(p[j] >= 0, "negative");
      z += p[j];
      tv += .5 * abs(p[j] - old);
    }
    check(abs(z - 1) < 1e-10, "normalization");
    err = max(err, abs(tv - budget[r]));
  }
  check(err < 1e-10, "displacement mismatch");
  return err;
}

void boundary(const Data &d, const Data &e, const State &s, Proposal &q,
              double rate, const string &name, int t, ofstream &out) {
  vector<Ray> rays;
  vector<string> names{"logit"};
  q.logits(s, .1 * cosfactor(t));
  rays.emplace_back(d, s.p, q.ql, false);
  for (bool calibrated : {false, true}) {
    double r = calibrated ? rate : .6 * cosfactor(t);
    for (string policy : {"raw", "guard", "veto"}) {
      for (int i = 0; i < R; i++) {
        double z = 0;
        for (int j = d.row[i]; j < d.row[i + 1]; j++) {
          double y = s.x[j] + r * q.dr[j];
          if (policy == "guard")
            y = max(y, max(.01 * s.x[j], 1e-30));
          if (policy == "veto" && y < 0)
            y = s.x[j];
          q.qr[j] = y * y;
          z += y * y;
        }
        check(z > 0, "empty proposal");
        for (int j = d.row[i]; j < d.row[i + 1]; j++)
          q.qr[j] /= z;
      }
      rays.emplace_back(d, s.p, q.qr, false);
      names.push_back((calibrated ? "match_" : "native_") + policy);
    }
  }
  Rows common = rays.front().w;
  for (auto &ray : rays)
    for (int i = 0; i < R; i++)
      common[i] = min({common[i], ray.cap[i], ray.w[i]});
  check(total(common) > 0, "boundary support");
  for (size_t k = 0; k < rays.size(); k++) {
    Vec p = s.p;
    double err = deposit(d, p, rays[k], common);
    out << name << ',' << t << ',' << names[k] << ',' << total(common) / R
        << ',' << err << ',' << loss(e, p) << ','
        << continue_loss(d, e, s, p, t) << '\n';
  }
}

void repeated(const Data &d, const Data &e, const Fit &a, int t,
              ofstream &out) {
  // Reset each arm to the same pre-update probabilities and moment history.
  const vector<string> arms{"logit", "pulse", "post", "shuffle"};
  for (bool matched : {false, true}) {
    vector<State> states(arms.size(), State(d));
    for (auto &s : states) {
      s.p = a.p;
      s.l.m = a.m;
      s.l.v = a.v;
    }
    vector<double> moved(arms.size(), 0), err(arms.size(), 0);
    Proposal q(d);
    for (int k = 0; k < 65; k++) {
      vector<Ray> rays;
      for (size_t i = 0; i < arms.size(); i++) {
        auto &s = states[i];
        s.refresh();
        q.step(s, t + k);
        if (arms[i] == "post" || arms[i] == "shuffle" ||
            (arms[i] == "pulse" && k == 0))
          scale_direction(d, s.p, q.dl, t + k, arms[i] == "shuffle");
        q.logits(s, .1 * cosfactor(t + k));
        rays.emplace_back(d, s.p, q.ql, false);
        if (!matched) {
          s.p = q.ql;
          moved[i] += rays.back().sum / R;
        }
      }
      if (matched) {
        Rows common = rays.front().w;
        for (const Ray &ray : rays)
          for (int i = 0; i < R; i++)
            common[i] = min({common[i], ray.cap[i], ray.w[i]});
        check(total(common) > 0, "repeated support");
        for (size_t i = 0; i < arms.size(); i++) {
          err[i] = max(err[i], deposit(d, states[i].p, rays[i], common));
          moved[i] += total(common) / R;
        }
      }
      if (k == 0 || k == 16 || k == 64) {
        check(k != 0 || states[1].p == states[2].p, "pulse mismatch");
        for (size_t i = 0; i < arms.size(); i++) {
          out << a.name << ',' << t << ',' << (matched ? "common" : "free")
              << ',' << arms[i] << ',' << k + 1 << ',' << moved[i] << ',';
          if (matched)
            out << err[i];
          out << ',' << loss(e, states[i].p) << '\n';
        }
      }
    }
  }
}

// T (total movement), A (allocation), D (direction). L uses ordinary logits,
// P uses post-moment rescaling. The two proposals use identical current
// moments.
void post_factorial(const Data &d, const Data &e, const State &s, Proposal &q,
                    const string &name, int t, ofstream &out) {
  Vec dl = q.dl;
  double original = q.logits(s, .1 * cosfactor(t));
  Vec plain = q.ql;
  scale_direction(d, s.p, q.dl, t, false);
  double post = q.logits(s, .1 * cosfactor(t));
  q.qr = q.ql;
  q.ql = plain;
  q.dl = dl;
  Vec p(s.n);
  for (bool T : {false, true}) {
    double target = T ? post : original;
    Plan plan(d, s, q, target);
    for (bool A : {false, true}) {
      auto allocation = A ? plan.ar : plan.al;
      auto weight = A ? plan.wr : plan.wl;
      double distortion = halfgap(prob(allocation), weight);
      for (bool D : {false, true}) {
        const Ray &ray = D ? plan.r : plan.l;
        double err = plan.apply(p, allocation, ray);
        int extended = 0;
        for (int i = 0; i < R; i++)
          extended += allocation[i] > ray.w[i] + 1e-12;
        out << name << ',' << t << ',' << (T ? 'P' : 'L') << (A ? 'P' : 'L')
            << (D ? 'P' : 'L') << ',' << target / R << ',' << plan.budget / R
            << ',' << (A ? plan.skipR : plan.skipL) << ',' << distortion << ','
            << extended << ',' << err << ',' << loss(e, p) << ','
            << continue_loss(d, e, s, p, t) << '\n';
      }
    }
  }
}
