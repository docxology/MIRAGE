# REMAP

**Replay Experiments on Movement Allocation Policies**

REMAP asks whether the same amounts of movement are more useful when reassigned to different rows of a transition model. For a row changing from probability vector *p* to *q*, the movement budget is half the sum of the absolute coordinate differences. This total variation (TV) distance lies between zero and one.

## Reassign a donor’s movement

```python
import numpy as np
from mirage import remap

# Two steps, two actions, one symbol and three clones
amounts = np.array([
    [[[0.10, 0.02, 0.05]], [[0.11, 0.06, 0.01]]],
    [[[0.06, 0.04, 0.02]], [[0.02, 0.03, 0.02]]],
])
tape = remap.Tape(amounts, provenance="world-2-seed-7-donor")
live = amounts[0, :, :, ::-1].copy()
order = remap.match(tape.amounts[0], live)
assigned = tape.replay(0, permutation=order)
np.testing.assert_array_equal(assigned, live)
np.testing.assert_array_equal(np.sort(assigned), np.sort(amounts[0]))

before = np.broadcast_to([0.9, 0.1], assigned.shape + (2,))
proposal = np.broadcast_to([0.8, 0.2], before.shape)
movement = remap.allocate(before, proposal, assigned)
np.testing.assert_allclose(movement.realized, assigned)

delayed = tape.replay(1, lag=1)
np.testing.assert_allclose(delayed.sum(), amounts[1].sum())
tape.save("experiment/amounts.npz")
restored = remap.Tape.load(
    "experiment/amounts.npz", shape=amounts.shape,
    provenance="world-2-seed-7-donor"
)
```

### Tape semantics

`Tape.record` accepts probability trajectories in state, action, source symbol, source clone and destination order. The resulting tape has one fewer timestep and no destination axis. `Tape(amounts, provenance)` accepts an existing four-axis array in step, action, source symbol and source clone order. Arrays are immutable float64 snapshots. Save and load use the SPLICE manifest and digest format. For the original headerless little-endian float64 files, use `Tape.legacy(path, provenance=...)`. The default shape is (2000, 3, 9, 32). Pass other dimensions explicitly. Headerless files require trusted external records of axis semantics and provenance because byte length alone cannot distinguish permutations.

### Independent controls

- `tape.replay(t)` returns a copy of the original amounts. Indexing is zero-based.
- A positive `lag` reads an earlier step, clipping to the first step. A negative lag reads a later step, clipping to the final step. `swap=1` exchanges neighbors and `swap=32` exchanges halves of each complete 64-step block. Incomplete blocks remain untouched. Timing interventions rescale the selected profile to the unmodified donor total at the current step. A zero profile cannot spend a positive budget.
- A prescribed `permutation` maps each recipient clone to one donor clone within its source symbol. The assignment is shared across actions, preserving each action–symbol multiset exactly.
- With `live=profile`, the recipient proposes desired TV amounts. Rescale the live profile to the donor total. The assignment solver independently minimizes the summed absolute donor–recipient mismatch for each symbol, with a single shared assignment across actions. This intervention uses online recipient information. It does not establish a physical identity for a latent clone.

### Feasibility

`allocate` uses the proposal to define a direction in probability space. It normalizes each chord by TV and clips the requested length at the first nonnegativity boundary. Directions whose TV is at most 10⁻¹³ stay stationary. Return values include requested movement, capacity, realized movement and final probabilities. Report the sum of absolute deviations divided by the sum of requested TV for nonzero budgets. The function leaves any shortfall in the affected row. Reallocation to other rows would be an additional intervention. This chord diagnostic differs from a nonlinear search along a signed-root or logit parameter trajectory.
