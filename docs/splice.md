# SPLICE

**State and Parameter-Level Interventions for Causal Experiments**

SPLICE forks immutable numerical states. Two branches can share the initial model, batch and schedule while exchanging only selected Adam moments. The first moment records exponentially weighted gradients, and the second records their squared magnitude. Altering one without the other creates a deliberately artificial optimizer state. Its outcome measures sensitivity to this intervention.

## A one-step counterfactual

```python
import numpy as np
from mirage import splice

recipient = splice.Checkpoint(
    {"logits": np.zeros(2), "m": np.array([0.2, -0.2]), "v": np.ones(2)},
    step=100, adam_step=100, provenance="recipient-seed-4"
)
donor = recipient.branch({"m": np.array([-0.2, 0.2])})
swapped = splice.mix(recipient, donor, fields=("m",))
fresh = splice.reset_adam(recipient)

gradient = np.array([0.03, -0.03])
for parent in (recipient, swapped, fresh):
    direction, moments = splice.adam_proposal(parent, gradient)
    child = moments.branch(
        {"logits": parent.arrays["logits"] + 0.01 * direction},
        step=parent.step + 1,
    )
    print(parent.digest, child.arrays["logits"], child.adam_step)

recipient.save("experiment/state.npz")
assert splice.Checkpoint.load("experiment/state.npz").digest == recipient.digest
```

Both counters start at zero and count completed updates. A checkpoint with `step=100` precedes the 101st scheduled update. A reset retains the scheduled learning rate and clears the two moments and their bias-correction age. A transplant preserves the recipient’s age by default. Select `counter="donor"` to transfer the donor’s age as well. Supplying `fields=()` isolates the counter.

`adam_proposal` returns a negative, bias-corrected direction and a state with advanced moments. Its defaults are β₁ = 0.9, β₂ = 0.999 and ε = 10⁻⁸. The caller supplies the parameterization and learning rate and advances the schedule explicitly when committing. Discard the proposed branch for a rollback. A no-update control must define separately whether the schedule advances or moments change.

## Reproduction contract

- Record all numerical inputs required to continue a trajectory, including parameters, moments, sampler position, and any random-generator state. The checkpoint can only restore arrays supplied by the caller.
- Every array is copied into immutable storage. Branches preserve names, dtypes and shapes. Before transplanting, verify the two states use compatible parameter meanings and coordinate order. Equal shapes alone cannot establish correspondence.
- Store the two parent digests, switched fields and intervention settings in the experiment record. A child retains the recipient provenance tag.
- Each checkpoint contains data-only NumPy arrays, a versioned manifest, and a SHA-256 digest covering names, shapes, dtypes, content, provenance and counters. Atomic replacement protects a completed file from partial writes. Check the expected digest against a separate trusted record for provenance authentication.

The tests exercise integrity failures, exact round trips, isolated history swaps, counter policies, first-step bias correction and immutable branches.
