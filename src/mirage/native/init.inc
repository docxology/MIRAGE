bool split = arm.size() == 3 && arm != "RRR" && arm != "DDD";
bool offset = arm == "Dhalf" || arm == "D128lag" || arm == "self" ||
              arm.substr(1) == "swap" || arm.substr(1) == "block" ||
              arm.substr(1) == "late" || arm.substr(1) == "early";
bool external = split || arm == "posterior" || arm == "usage" ||
                arm == "soft" || arm == "marginal" || arm == "pose";
unique_ptr<Fit> d;
if (external)
  d = make_unique<Fit>(D, "fixed_logit", dir / "second");
vector<Row> tape;
if (offset && arm[0] != 'D')
  tape = loadTape(root / "RRR" / "tape.bin");
Row ring[32];
Vec pm(a.size), pv(a.size);
#include "assignment_init.inc"
