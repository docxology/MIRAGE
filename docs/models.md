# Predicting observations and localizing an agent

The shared probe compares sequence predictors with transition tables on the same observation stream. It answers three questions. How surprising is the next view? How surprising is the view three transitions ahead? Can a decoder recover the agent’s current pose from its representation?

## Inputs and prediction tasks

A walk contains aligned integer vectors of observations, actions and pose labels. Action at index *t* takes the agent from pose *t* to pose *t + 1*. Training uses observations and actions only. Labels are reserved for fitting and scoring the localization probe. Observation IDs start at zero and the three action IDs are 0, 1 and 2. A clone table stores one matrix per action, with 32 consecutive source or destination clones per observation symbol.

For every learner we reset the representation at the start of each 32-transition segment. The evaluation walk of 8,193 observations yields 256 segments. Consecutive segments share a boundary observation, with each transition counted once. We discard any incomplete tail.

| Output | Unit | Estimator |
|---|---|---|
| `next_bits` | Bits per next observation | Mean negative log base two probability of the observed next symbol over all 8,192 transitions. Each prediction uses observations through the present and the prescribed outgoing action. |
| `multistep_bits` | Bits per three-step forecast | At position 29 in each segment, forecast the symbol at position 32 using the next three prescribed actions. Average negative log base two probability over the 256 forecasts. |
| `localization` | Fraction correct | Exact pose classification from the current symbol and representation at positions 8 through 31, averaged over all 6,144 test positions. |

For a clone graph, the initial posterior is uniform over the first symbol’s clones. Multiply by the selected transition block, score its total probability, then normalize. A zero-probability event incurs the full coding penalty before filtering restarts uniformly over the observed block. Logarithms use a probability floor of 10⁻³⁰⁰. A completely unsupported row carries no outgoing probability. The three-step forecast propagates through the full latent transition matrices without intermediate conditioning.

For a neural predictor the three-step forecast sums over **every possible pair of intervening observations**. Each term multiplies the three conditional probabilities along that path. Both models thus receive the same information at the origin. Neither observed intermediate symbol updates a forecast. The three-step score refers to the final symbol alone and is not divided by three.

The localization decoder fits a separate affine ridge regression per current symbol on an independent 10,000-observation calibration walk. Its input is the 32-dimensional conditional clone posterior, GRU hidden state or Transformer output before reading the current action. It predicts one-hot poses observed in calibration. We center features, leave the intercept unpenalized, and set the ridge coefficient to 1% of the mean diagonal of the centered feature Gram matrix with a minimum coefficient of 10⁻¹⁴. The highest score wins, breaking ties by increasing pose ID. Missing symbols and unseen poses count as misses. This is a supervised readout of pose information. Behaviorally indistinguishable poses and unequal visitation may lower the score.

## Neural baselines

Both models receive a learned 32-dimensional embedding of the current symbol paired with the preceding action. A separate action code marks segment starts. A linear output layer produces three heads, one per prescribed action. The outgoing action selects the prediction head without changing the current representation.

- **GRU** uses a single unidirectional recurrent layer of width 32.
- **Transformer** uses learned absolute positions and one causally masked layer with four heads, 32 channels, a 64-unit GELU feed-forward layer and zero dropout.

Train with CPU float32, a single PyTorch thread, Adam at a default fixed learning rate of 0.003, mean next-symbol cross entropy in nats and global gradient norm clipping at 1. Each update uses exactly 64 windows of 32 predictions selected by the caller’s shared start matrix. Report trainable parameter counts alongside each model because the architectures differ in size. Numerical equality across hardware and PyTorch releases is not guaranteed.

## Using the API

The caller supplies independent training, calibration and test walks. Set `n_symbols` from the environment’s observation alphabet. Use the same window starts for each learner.

```python
import numpy as np
from mirage import models

starts = np.random.default_rng(7).integers(
    len(train_walk[0]) - 32, size=(2000, 64)
)
model = models.train(
    "gru", train_walk, starts, n_symbols, seed=7, checkpoint="run/gru.pt"
)
scores = models.evaluate(model, calibration_walk, test_walk, n_poses)
parameters = sum(p.numel() for p in model.parameters())
clone_scores = models.evaluate(table, calibration_walk, test_walk, n_poses)
```

Checkpoints contain model and optimizer states, update number, architecture and optimizer settings, and a SHA-256 digest of both training streams and completed batch starts. The trainer replaces the destination atomically every 250 updates and at completion. Pass the full intended start matrix when resuming. The trainer rejects incompatible metadata, shortened schedules and changed completed batches. It accepts a longer continuation with the exact same prefix. Use one destination per run.

The probe tests check an analytic Markov-chain forecast, independent enumeration of neural forecasts, causal masking, unseen symbols, calibrated recovery in a four-pose cycle, invariance to training labels and exact optimizer restart.
