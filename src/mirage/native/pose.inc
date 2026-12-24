Cross conditionOnPose(const Samples &r, const Samples &d, const Data &D,
                      int begin, const vector<int> &pose) {
  int np = 1 + *max_element(pose.begin(), pose.end());
  vector<Gamma> rs(np), ds(np);
  vector<int> seen(np), sym(np);
  for (int t = 0; t < Ctx; t++) {
    int state = pose[begin + t], s = D.obs[begin + t];
    check(state >= 0 && state < np, "bad pose");
    check(seen[state] == 0 || sym[state] == s, "inconsistent pose");
    sym[state] = s;
    seen[state]++;
    for (int i = 0; i < K; i++) {
      rs[state][i] += r[t][i];
      ds[state][i] += d[t][i];
    }
  }
  Cross out{};
  for (int k = 0; k < np; k++)
    if (seen[k])
      for (int i = 0; i < K; i++)
        for (int j = 0; j < K; j++)
          out[sym[k]][i][j] += rs[k][i] * ds[k][j] / seen[k];
  return out;
}
