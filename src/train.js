import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { KdaLayer } from "./kda.js";
import { DiagonalRnnLayer } from "./rnn.js";
import { startServer } from "./server.js";
import { ProxyAgent, setGlobalDispatcher } from "undici";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const DATA_DIR = path.join(ROOT, "data");
const OUT_DIR = path.join(ROOT, "results");
const DATA_URLS = [
  "https://huggingface.co/datasets/Trelis/tiny-shakespeare/resolve/main/input.txt",
  "https://huggingface.co/datasets/SamPIngram/tinyshakespeare/resolve/main/input.txt",
  "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
];
const VOCAB_SIZE = 512, DIM = 32, TRAIN_RATIO = 0.90, EPOCHS = 18;
const PORT = Number(process.env.PORT || 4173);
const PUNCT_RE = /^\p{P}+$/u;

function args() {
  const values = process.argv.slice(2);
  const get = (name) => {
    const i = values.findIndex(x => x === name || x.startsWith(name + "="));
    return i < 0 ? undefined : values[i].includes("=") ? values[i].slice(values[i].indexOf("=") + 1) : values[i + 1];
  };
  const seedArg = get("--seeds") ?? get("--seed");
  const seeds = seedArg ? seedArg.split(",").map(Number) : [1, 2, 3, 4, 5];
  if (!seeds.length || seeds.some(x => !Number.isSafeInteger(x) || x < 0)) throw new Error("Seeds must be non-negative integers, e.g. --seeds 1,2,3,4,5");
  const proxy = get("--proxy") || process.env.HTTPS_PROXY || process.env.https_proxy || process.env.HTTP_PROXY || process.env.http_proxy;
  if (proxy) {
    const normalized = /^\d+$/.test(proxy) ? `http://127.0.0.1:${proxy}` : (/^https?:\/\//.test(proxy) ? proxy : `http://${proxy}`);
    setGlobalDispatcher(new ProxyAgent(normalized));
    console.log(`Using proxy: ${normalized}`);
  }
  return { seeds: [...new Set(seeds)], proxy };
}

async function loadText() {
  await fs.mkdir(DATA_DIR, { recursive: true });
  const local = path.join(DATA_DIR, "input.txt");
  try { if ((await fs.stat(local)).size > 1000) return await fs.readFile(local, "utf8"); } catch {}
  console.log("Downloading Tiny Shakespeare dataset...");
  const failures = [];
  for (const url of DATA_URLS) {
    try {
      const response = await fetch(url, { signal: AbortSignal.timeout(60000), redirect: "follow" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const text = await response.text();
      if (text.length < 100000 || text.trimStart().startsWith("<!DOCTYPE html")) throw new Error("Unexpected dataset content");
      await fs.writeFile(local, text, "utf8");
      return text;
    } catch (e) { failures.push(`${url}: ${e.message}`); }
  }
  throw new Error("Dataset download failed:\n" + failures.join("\n") + "\nPlace the corpus at data/input.txt or retry with --proxy 7897.");
}

function tokenize(text) { return text.match(/[A-Za-z]+(?:'[A-Za-z]+)?|\d+|[^\sA-Za-z\d]/gu) || []; }

function buildVocabulary(tokens) {
  const counts = new Map();
  for (const token of tokens) counts.set(token, (counts.get(token) || 0) + 1);
  const ranked = [...counts.entries()].sort((a, b) => b[1] - a[1]);
  const punctuation = ranked.filter(([t]) => PUNCT_RE.test(t));
  const words = ranked.filter(([t]) => !PUNCT_RE.test(t));
  const vocab = ["<unk>", ...punctuation, ...words].slice(0, VOCAB_SIZE).map((entry, i) => i === 0 ? entry : entry[0]);
  const ids = new Map(vocab.map((t, i) => [t, i]));
  return { vocab, encode: tokens.map(t => ids.get(t) ?? 0) };
}

// Each example at position t uses only tokens through t and predicts the original token at t+1.
// Test state is warmed using the preceding training context, but no test labels/features leak backward.
function makeFeatures(layer, ids, tokens, from, to) {
  layer.reset();
  for (let t = 0; t < from; t++) layer.step(ids[t]);
  const features = [], labels = [], nextTokens = [];
  for (let t = from; t < to - 1; t++) {
    features.push(layer.step(ids[t]));
    const next = tokens[t + 1];
    labels.push(PUNCT_RE.test(next) ? 1 : 0);
    nextTokens.push(next);
  }
  return { features, labels, nextTokens };
}

function sigmoid(x) { if (x < -30) return 0; if (x > 30) return 1; return 1 / (1 + Math.exp(-x)); }

function trainHead(features, labels, dim) {
  const w = new Float64Array(dim + 1), m = new Float64Array(dim + 1), v = new Float64Array(dim + 1);
  const positives = labels.reduce((s, x) => s + x, 0), negatives = labels.length - positives;
  const posWeight = Math.min(8, negatives / Math.max(1, positives));
  const lr = 0.025, b1 = 0.9, b2 = 0.999, eps = 1e-8;
  let step = 0;
  for (let epoch = 0; epoch < EPOCHS; epoch++) {
    let loss = 0;
    for (let n = 0; n < features.length; n++) {
      const x = features[n], y = labels[n];
      let z = w[dim]; for (let j = 0; j < dim; j++) z += w[j] * x[j];
      const p = sigmoid(z), weight = y ? posWeight : 1;
      const clipped = Math.max(1e-7, Math.min(1 - 1e-7, p));
      loss += -weight * (y ? Math.log(clipped) : Math.log(1 - clipped));
      const error = (p - y) * weight; step++;
      for (let j = 0; j <= dim; j++) {
        const g = j === dim ? error : error * x[j];
        m[j] = b1 * m[j] + (1 - b1) * g; v[j] = b2 * v[j] + (1 - b2) * g * g;
        w[j] -= lr * (m[j] / (1 - b1 ** step)) / (Math.sqrt(v[j] / (1 - b2 ** step)) + eps);
      }
    }
    if (epoch === EPOCHS - 1) console.log(`    readout weighted BCE=${(loss / features.length).toFixed(4)}`);
  }
  return w;
}

function score(x, w) { let z = w[w.length - 1]; for (let j = 0; j < x.length; j++) z += w[j] * x[j]; return sigmoid(z); }

function binaryMetrics(rows) {
  let tp = 0, fp = 0, fn = 0, tn = 0;
  for (const r of rows) {
    if (r.pred && r.actual) tp++; else if (r.pred) fp++; else if (r.actual) fn++; else tn++;
  }
  const precision = tp / Math.max(1, tp + fp), recall = tp / Math.max(1, tp + fn);
  return { precision, recall, f1: 2 * precision * recall / Math.max(1e-12, precision + recall),
    accuracy: (tp + tn) / Math.max(1, rows.length), support: tp + fn, tp, fp, tn, fn, examples: rows.length };
}

function evaluate(features, labels, nextTokens, weights, vocab) {
  const probabilities = features.map(x => score(x, weights));
  const rows = probabilities.map((p, i) => ({ probability: p, pred: p >= 0.5, actual: labels[i] === 1, token: nextTokens[i] }));
  const overall = binaryMetrics(rows);
  const symbols = [...new Set(vocab.filter(t => PUNCT_RE.test(t) && t !== "<unk>"))].sort();
  const perSymbol = symbols.map(symbol => {
    const subset = rows.filter(r => r.token === symbol || !PUNCT_RE.test(r.token));
    const m = binaryMetrics(subset.map(r => ({ pred: r.pred, actual: r.token === symbol })));
    return { symbol, ...m };
  }).filter(x => x.support > 0);
  const thresholds = Array.from({ length: 9 }, (_, i) => Number(((i + 1) / 10).toFixed(1))).map(threshold => ({
    threshold, ...binaryMetrics(rows.map(r => ({ pred: r.probability >= threshold, actual: r.actual })))
  }));
  return { overall, perSymbol, thresholds, positiveRate: labels.reduce((a, b) => a + b, 0) / Math.max(1, labels.length) };
}

function summarize(values) {
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const variance = values.length > 1 ? values.reduce((a, b) => a + (b - mean) ** 2, 0) / (values.length - 1) : 0;
  return { mean, sd: Math.sqrt(variance), n: values.length, sdType: "sample" };
}
function summarizeMetrics(runs, key) {
  return Object.fromEntries(["precision", "recall", "f1", "accuracy"].map(metric => [metric, summarize(runs.map(r => r[key][metric]))]));
}
function summarizePairs(runs) {
  return Object.fromEntries(["precision", "recall", "f1", "accuracy"].map(metric => [metric, summarize(runs.map(r => r.kda[metric] - r.diagonalRnn[metric]))]));
}

async function main() {
  const { seeds } = args();
  console.log(`\nKDA punctuation detection · ${seeds.length} seed(s): ${seeds.join(", ")}`);
  const raw = await loadText(), tokens = tokenize(raw), { vocab, encode } = buildVocabulary(tokens);
  const split = Math.floor(encode.length * TRAIN_RATIO);
  const runs = [];
  console.log(`Corpus: ${tokens.length.toLocaleString()} tokens | vocab: ${vocab.length}/${VOCAB_SIZE} | chronological split: ${split}/${encode.length - split}\n`);

  for (const seed of seeds) {
    console.log(`[seed ${seed}] KDA encoder + readout`);
    const train = makeFeatures(new KdaLayer(vocab.length, DIM, seed), encode, tokens, 0, split);
    const test = makeFeatures(new KdaLayer(vocab.length, DIM, seed), encode, tokens, split - 1, encode.length);
    const kdaWeights = trainHead(train.features, train.labels, DIM);
    const kda = evaluate(test.features, test.labels, test.nextTokens, kdaWeights, vocab);

    console.log(`[seed ${seed}] Diagonal RNN encoder + readout`);
    const rnnTrain = makeFeatures(new DiagonalRnnLayer(vocab.length, DIM, seed), encode, tokens, 0, split);
    const rnnTest = makeFeatures(new DiagonalRnnLayer(vocab.length, DIM, seed), encode, tokens, split, encode.length);
    const rnnWeights = trainHead(rnnTrain.features, rnnTrain.labels, DIM);
    const diagonalRnn = evaluate(rnnTest.features, rnnTest.labels, rnnTest.nextTokens, rnnWeights, vocab);
    runs.push({ seed, kda: kda.overall, diagonalRnn: diagonalRnn.overall, kdaPerSymbol: kda.perSymbol, diagonalRnnPerSymbol: diagonalRnn.perSymbol,
      kdaThresholds: kda.thresholds, diagonalRnnThresholds: diagonalRnn.thresholds });
    if (seed === seeds[0]) {
      runs[0].kdaPositiveRate = kda.positiveRate;
      runs[0].rnnPositiveRate = diagonalRnn.positiveRate;
    }
    console.log(`  F1 KDA ${(kda.overall.f1 * 100).toFixed(2)}% | RNN ${(diagonalRnn.overall.f1 * 100).toFixed(2)}%`);
  }

  const kdaSummary = summarizeMetrics(runs, "kda"), rnnSummary = summarizeMetrics(runs, "diagonalRnn");
  const pairedDelta = summarizePairs(runs);
  const positiveRate = runs[0].kdaPositiveRate;
  const majorityAccuracy = Math.max(positiveRate, 1 - positiveRate);
  const majority = { positiveRate, negativeRate: 1 - positiveRate, majorityClass: positiveRate >= 0.5 ? "punctuation" : "non-punctuation",
    precision: positiveRate >= 0.5 ? positiveRate : 0, recall: positiveRate >= 0.5 ? 1 : 0,
    f1: positiveRate >= 0.5 ? 2 * positiveRate / (1 + positiveRate) : 0,
    accuracy: majorityAccuracy, tp: positiveRate >= 0.5 ? runs[0].kda.support : 0,
    fp: positiveRate >= 0.5 ? runs[0].kda.examples - runs[0].kda.support : 0,
    tn: positiveRate < 0.5 ? runs[0].kda.examples - runs[0].kda.support : 0,
    fn: positiveRate < 0.5 ? runs[0].kda.support : 0 };

  const result = {
    generatedAt: new Date().toISOString(), dataset: "Tiny Shakespeare (Little Shakespeare)",
    source: "Tiny Shakespeare mirrors (Hugging Face / Karpathy GitHub)",
    config: { vocabSize: VOCAB_SIZE, actualVocabSize: vocab.length, latentDim: DIM, kdaLayers: 1, epochs: EPOCHS,
      trainRatio: TRAIN_RATIO, threshold: 0.5, seeds, trainableEncoder: false, split: "chronological", sd: "sample" },
    corpus: { tokenCount: tokens.length, trainExamples: split - 1, testExamples: encode.length - split, testPositiveRate: positiveRate },
    overall: { precision: kdaSummary.precision.mean, recall: kdaSummary.recall.mean, f1: kdaSummary.f1.mean, accuracy: kdaSummary.accuracy.mean },
    perSymbol: runs[0].kdaPerSymbol,
    experiment: { seeds, latentDim: DIM, trainableEncoder: false, split: "first 90% train / final 10% test; chronological" },
    runs,
    summary: { kda: kdaSummary, diagonalRnn: rnnSummary, pairedDelta },
    baselines: { majority },
    ablation: { description: "Fixed random encoders; independently trained logistic readouts; O(d²) recurrent state updates.",
      kda: resultMetricMeans(kdaSummary), diagonalRnn: resultMetricMeans(rnnSummary),
      perSymbol: { kda: runs[0].kdaPerSymbol, diagonalRnn: runs[0].diagonalRnnPerSymbol } }
  };
  await fs.mkdir(OUT_DIR, { recursive: true });
  await fs.writeFile(path.join(OUT_DIR, "metrics.json"), JSON.stringify(result, null, 2));
  console.log("\n=== MULTI-SEED SUMMARY (mean ± sample SD) ===");
  for (const metric of ["precision", "recall", "f1", "accuracy"]) {
    const a = kdaSummary[metric], b = rnnSummary[metric], d = pairedDelta[metric];
    console.log(`${metric.padEnd(10)} KDA ${(a.mean*100).toFixed(2)} ± ${(a.sd*100).toFixed(2)}% | RNN ${(b.mean*100).toFixed(2)} ± ${(b.sd*100).toFixed(2)}% | Δ ${(d.mean*100).toFixed(2)} ± ${(d.sd*100).toFixed(2)} pp`);
  }
  console.log(`Majority baseline accuracy: ${(majority.accuracy*100).toFixed(2)}% | test punctuation rate: ${(positiveRate*100).toFixed(2)}%`);
  console.log("Saved results/metrics.json");
  startServer({ port: PORT, result });
}

function resultMetricMeans(summary) {
  return Object.fromEntries(Object.entries(summary).map(([key, value]) => [key, value.mean]));
}

main().catch(error => { console.error("\nExperiment failed:", error); process.exitCode = 1; });
