#include "basis.h" 
#include "branches.h"
#include "exchange.h"
#include "extra.h"
#include "fit.h"
#include "replay.h"
int main(int argc, char **argv) {
  if (argc != 7)
    return 2;
  string mode = argv[5];
  if (mode == "fit")
    return fit_entry(5, argv);
  if (mode == "replay")
    return replay_entry(7, argv);
  if (mode == "policy" || mode == "probes")
    return branch_entry(5, argv);
  if (mode == "extra")
    return extra_entry(5, argv);
  if (mode == "exchange")
    return exchange_entry(5, argv);
  return 2;
}
