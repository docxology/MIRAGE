if (arm == "pose" || arm == "posterior" || arm == "usage" || arm == "soft" ||
    arm == "marginal") {
  if (t % 25 == 0)
    map.learn(a, *d, t, arm);
  x = map.apply(don, arm);
  d->propose(t);
  check(gap(d->tv, don) < 1e-14, "donor drift");
  d->commit(t);
} else if (arm == "random")
  x = map.apply(don, arm);
else
  throw runtime_error("unknown arm");
