// Diagnostic, read alongside scripts/transfer.cpp:89-102. All files go to temp.
#include "basis.h"
#include "branches.h"
int main(int argc, char **argv) {
  fs::path tmp(argv[1]);
  Data d(tmp / "in0.dat"), e = heldout(d, tmp / "test0.dat"),
                           e2 = heldout(d, tmp / "replicate.dat");
  Fit l(d, "logit", tmp / "triple"), p(d, "post", tmp / "triple"),
      q(d, "post_shuffle", tmp / "triple"), l2(d, "logit", tmp / "double"),
      p2(d, "post", tmp / "double"), lm(d, "logit", tmp / "proportional");
  double ml = 0, mp = 0, mq = 0, matched = 0, restored = 0, shortfall = 0,
         worst = 0;
  for (int t = 0; t < 65; t++) {
    for (auto a : {&l, &p, &q, &l2, &p2, &lm})
      a->propose(t);
    Rows common, both, prop;
    for (int i = 0; i < R; i++) {
      common[i] = min({l.tv[i], p.tv[i], q.tv[i]});
      both[i] = min(l2.tv[i], p2.tv[i]);
      if (common[i] == l.tv[i])
        ml++;
      else if (common[i] == p.tv[i])
        mp++;
      else
        mq++;
    }
    double factor = min(1., total(common) / total(lm.tv));
    for (int i = 0; i < R; i++)
      prop[i] = factor * lm.tv[i];
    l.commit(t, &common);
    p.commit(t, &common);
    q.commit(t, &common);
    l2.commit(t, &both);
    p2.commit(t, &both);
    lm.commit(t, &prop);
    matched += l.got_tv;
    restored += lm.got_tv;
    shortfall += max(0., l.got_tv - lm.got_tv);
    worst = max(worst, abs(l.got_tv - lm.got_tv));
  }
  cout << setprecision(17) << ml / (65 * R) << "," << mp / (65 * R) << ","
       << mq / (65 * R) << "," << matched << "," << restored << "," << shortfall
       << "," << worst;
  for (auto u : {&e, &e2})
    for (auto a : {&l, &p, &q, &l2, &p2, &lm})
      cout << "," << loss(*u, a->p);
  cout << endl;
}
