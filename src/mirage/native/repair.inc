// Optional robustness control. Preserve accepted row lengths, redistribute
// deficits using native root slack.
if (repair) {
  Row got{}, slack{};
  double moved = 0, room = 0;
  for (int r = 0; r < R; r++) {
    for (int j = D.row[r]; j < D.row[r + 1]; j++)
      got[r] += .5 * abs(a.p[j] - a.q[j]);
    moved += got[r];
    slack[r] = max(0., a.tv[r] - got[r]);
    room += slack[r];
  }
  double missing = R * target - moved;
  if (abs(missing) > R * (1e-12 + target * 1e-7)) {
    check(room > 0 && missing < room, "insufficient room");
    Row revised{};
    for (int r = 0; r < R; r++)
      revised[r] = missing > 0 ? got[r] + slack[r] * (missing / room)
                               : got[r] * (R * target / moved);
    changes << t + 1 << ',' << target << ',' << missing / R << ','
            << gap(revised, x) << '\n';
    x = revised;
    a.trial(a.rate);
    a.shorten(x, true);
  }
}
