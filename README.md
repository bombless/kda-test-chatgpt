# KDA Punctuation Lab

A small, reproducible experiment on **Tiny Shakespeare** (often called Little Shakespeare): predict whether the next token is punctuation using one Kimi Delta Attention (KDA) layer and a binary classifier.

## Run

Requires Node.js 20+ and network access on the first run. Install dependencies with `npm install` after cloning (the proxy support uses Undici).

```bash
npm start
```

By default, the experiment runs seeds `1,2,3,4,5`. To choose a single seed or a custom set:

```bash
npm start -- --seed 42
npm start -- --seeds 1,2,3,4,5,6,7,8,9,10
npm start -- --seeds 1,2,3,4,5 --proxy 7897
```

The downloader tries Hugging Face mirrors first and then the original Karpathy GitHub URL. It downloads the corpus to `data/input.txt`, builds a 512-entry vocabulary, encodes train/test splits, runs the KDA recurrent layer, trains the binary readout, evaluates it, writes reports, and starts the server.

- Dashboard: http://localhost:4173
- JSON metrics: http://localhost:4173/metrics
- Use a local HTTP proxy (for example Clash): `npm start -- --proxy 7897` (also accepts `--proxy http://127.0.0.1:7897`)
- Override port: `PORT=8080 npm start`
- Offline: place the corpus at `data/input.txt` before running.

## Model

- Vocabulary cap: 512 tokens (rare tokens map to `<unk>`)
- KDA layers: 1
- Latent dimension: 32
- Task: binary label for the next token, `is_punctuation(next_token)`
- Split: first 90% train, final 10% test (chronological)
- Readout: sigmoid logistic head trained with Adam and positive-class weighting
- Threshold: 0.5

The experiment now runs two recurrent encoders with the same vocabulary, latent dimension, chronological split, binary readout, optimizer, and epoch count:

- **KDA**: the gated delta-rule matrix-state recurrence below.
- **Diagonal RNN baseline**: a matrix-valued bank of diagonal Elman recurrences. Each token updates all `d × d` hidden-state cells using a recurrent retention term, a token-dependent input term, `tanh`, and a gated interpolation. This gives it `O(d²)` per-token state-update work, comparable in order to the KDA matrix-state update, while using a conventional recurrent hidden-state update rather than KDA's key/value delta correction.

This is a compute-order-matched baseline, not an exact FLOP-matched or parameter-matched comparison; the two update rules have different constant factors. Both models use separately initialized fixed encoders and independently trained logistic readouts. The dashboard and `results/metrics.json` report the two test-set results side by side.

The KDA recurrent layer uses the KDA gated delta-rule update:

```text
S_t = (I - beta_t k_t k_t^T) Diag(alpha_t) S_(t-1) + beta_t k_t v_t^T
o_t = S_t^T q_t
```

`alpha_t` is channel-wise (fine-grained) rather than a single scalar forget gate. The implementation is a compact educational single-head recurrent KDA layer, not a reproduction of Kimi Linear's optimized multi-head/chunkwise kernels. Its projection/embedding parameters are seeded and fixed; the binary readout is trained. This keeps the experiment dependency-free and fast enough to run with plain Node.js.

## Metrics

The overall row reports binary punctuation-vs-non-punctuation precision, recall, F1 and accuracy.

Each punctuation row is a one-vs-rest diagnostic over examples whose next token is either that punctuation mark or a non-punctuation token. Other punctuation marks are excluded from that row. This makes per-symbol recall and precision meaningful without changing the requested binary output head into a punctuation multiclass model.

Results are written to:
- `results/metrics.json` (raw per-seed results, mean ± sample SD, paired KDA − RNN deltas, confusion matrices and majority baseline)
- `results/model.json` (legacy single-run artifact; multi-seed runs currently write metrics only)

## Reference

The KDA recurrence follows the fine-grained diagonal gating and delta-rule update described in [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692).

## Notes

This is an experiment, not a claim that a tiny fixed random KDA feature extractor matches a fully end-to-end trained language model. For a stronger baseline, train the KDA projections end-to-end, compare against a majority-class and n-gram baseline, and report confidence intervals across multiple seeds.


## Multi-seed protocol

The default run uses five seeds. Each seed initializes both encoders from the same seed value, uses the same first-90%/last-10% chronological split, and trains a separate logistic readout for each encoder. The test recurrent state is warmed by the preceding training tokens so predictions at the test boundary retain their available left context; features for each prediction use no future tokens.

The metrics JSON preserves each seed's raw KDA and Diagonal RNN scores, confusion counts (TP/FP/TN/FN), punctuation prevalence, threshold scans, and per-symbol diagnostics. The summary reports mean and **sample** standard deviation (n-1) for Precision, Recall, F1 and Accuracy, plus paired per-seed KDA-minus-RNN differences. A majority-class baseline is included.

The encoder remains fixed and random; only the logistic readout is trained. The two recurrent updates are both O(d²), which is an asymptotic comparison rather than a claim of exact FLOP, parameter, memory-traffic, or runtime matching. Results should not be interpreted as evidence that end-to-end trained KDA outperforms RNN.
