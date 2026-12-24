# Using the MIRAGE environments

A world is a deterministic graph. Each pose emits one observation, so different places can look identical. A world has three actions. Its hidden transition table and pose labels are for simulation, evaluation and explicitly identified diagnostic interventions. Keep them out of learner inputs.

## Generate a paired sample

```python
from mirage import environments as env

worlds = env.generate()
encoder = env.fit_encoder(worlds)
room = worlds[0]
from_pixels = encoder.encode(room)

views = env.render(room)
obs, actions, pose = room.walk(20_000, seed=0)
codes, acts_v, pose_v = from_pixels.walk(20_000, seed=0)
assert (actions == acts_v).all() and (pose == pose_v).all()
print(views.shape, env.describe(from_pixels)["visual"]["oracle_impurity"])
```

A walk of length *n* returns *n* observations, actions and pre-action poses. Pair observation *t* and action *t* with observation *t + 1*. The last action has no recorded target. For a thematic overview, inspect a frame with `views[pose[0]]`. Render the symbolic world before encoding.

## Benchmark design

| Family | Construction | Actions in order |
|---|---|---|
| Historical | Four-by-five room, shuffled labels, partition, two-by-ten strip and ring | Forward, turn left, turn right |
| Rooms | Split a four-by-five or five-by-eight room once per axis and open a doorway on each wall segment | Forward, turn left, turn right |
| Maze | Build a randomized Kruskal spanning tree, then restore one bypass per ten cells | Forward, turn left, turn right |
| Graph | One randomly ordered Hamiltonian cycle and two random permutations over all poses | Traverse the selected directed edge |

Grid poses are numbered by cell, then by heading in north, east, south, west order. Forward at a wall leaves the pose unchanged. Grid symbols are shared among all four headings in a cell. Graph symbols are assigned to individual poses. These choices make cross-family comparisons sensitive both to connectivity and to action semantics.

Each new family has 80- and 160-pose worlds with five or ten balanced symbolic observations. The instance numbered zero in each combination is for development. Instances one through four remain held out for evaluation. This gives 12 development worlds and 48 held-out worlds. The five historical layouts retain their own split and nine-symbol histogram. Each new instance has a deterministic generator seed. The configured aliasing levels use distinct graphs, so do not interpret their aggregate difference as a single-world label intervention.

The constructor checks strong connectivity in both directions. `World.classes()` starts by grouping poses with the same observation. It repeatedly splits each group by the three successor groups until the partition stops changing. Two poses left together then produce the same observation sequence under every finite action sequence. The summary reports both the number of equivalence classes and the number of poses in classes with multiple members.

## Reading the visual benchmark

Every pose produces a deterministic 32 × 32 RGB view. Local surfaces share a ten-color material palette. Visible portals reveal nearby surface colors. In a grid the left and right openings show the neighbor reached after turning and advancing. In a graph the three portals show the outputs of the three actions. No pose index is painted into the image.

The encoder learns from the **1,440 development views**. It pools each image into eight-by-eight RGB features, centers them, retains twelve principal components, then learns ten prototypes with deterministic farthest-first initialization and up to 100 Lloyd iterations. It receives pixels alone. All models share the resulting frozen quantizer. Some worlds use fewer than ten prototypes. Each world renumbers its used codes contiguously and preserves the original IDs in `code_ids`.

To avoid small differences between numerical libraries, persist the fitted parameters once with `encoder.save(path)` on a new path and reuse `env.Encoder.load(path)`. The file records the twelve training world names. The loader checks the parameter and world-name fingerprint. The per-world visual metadata includes a separate hash of the RGB frames.

| Diagnostic | Meaning |
|---|---|
| `collision_rate` | Chance that two different uniformly sampled poses share a symbol or code |
| `oracle_codes` | Counts with one row per local visual code and one column per oracle symbol |
| `oracle_impurity` | Fraction of poses whose oracle symbol differs from the majority symbol within their code |
| `split_symbols` and `merged_codes` | Counts of symbols mapped to several codes and codes shared by several symbols |
| `pca_mse` and `codebook_mse` | Reconstruction error per pooled RGB channel after projection and quantization, using intensities in [0, 1] |
| `required_clones_per_symbol` | Largest number of poses under one observed code, for a one-to-one pose assignment |
| `excess_poses_at_k32` | Number of poses exceeding the per-code capacity of 32 clones, summed over codes |

Visual codes can split a symbolic observation by revealing a doorway and can merge two different wall colors. The paired contrast therefore measures how changing the observation representation affects learning. Transfer to natural images remains an open question. Compare predictive loss within an observation track because the possible targets and their entropies change across tracks.

## Evaluation safeguards

Use all valid pose–action pairs for structural evaluation and retain uncovered poses in the denominator. Random walks in mazes can leave some poses unseen even when every action–observation transition block is present. Report calibration coverage and clone capacity alongside structural recovery. A high error in an over-capacity world may reflect the representation limit as well as optimizer behavior.

The historical symbolic layout and walk definitions follow the [original study](https://thestacks.org/publications/gradient-descent-on-the-sphere-learns-cognitive-maps-under-strong-aliasing-01m88e4b9eg2g6mvyj5n4b22vr) and the independent audit records. The test suite checks one archived 8,193-observation probe per historical world by SHA-256, verifies paired action and pose sequences, checks visual fit isolation, and rejects tampered saved parameters.
