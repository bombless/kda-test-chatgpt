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

function configureProxy() {
  const args = process.argv.slice(2);
  const index = args.indexOf("--proxy");
  const inline = args.find(arg => arg.startsWith("--proxy="));
  let proxy = inline ? inline.slice("--proxy=".length) : (index >= 0 ? args[index + 1] : undefined);
  proxy ||= process.env.HTTPS_PROXY || process.env.https_proxy || process.env.HTTP_PROXY || process.env.http_proxy;
  if (!proxy) return;
  if (/^[0-9]+$/.test(proxy)) proxy = `http://127.0.0.1:${proxy}`;
  else if (!proxy.startsWith("http://") && !proxy.startsWith("https://")) proxy = `http://${proxy}`;
  setGlobalDispatcher(new ProxyAgent(proxy));
  console.log(`Using proxy: ${proxy}`);
}
const VOCAB_SIZE = 512;
const DIM = 32;
const TRAIN_RATIO = 0.90;
const EPOCHS = 18;
const PORT = Number(process.env.PORT || 4173);
const PUNCT_RE = /^\p{P}+$/u;

async function loadText() {
  await fs.mkdir(DATA_DIR, { recursive: true });
  const local = path.join(DATA_DIR, "input.txt");
  try {
    const stat = await fs.stat(local);
    if (stat.size > 1000) return await fs.readFile(local, "utf8");
  } catch {}
  console.log("Downloading Tiny Shakespeare dataset (trying mirrors)...");
  const failures = [];
  for (const url of DATA_URLS) {
    try {
      console.log(`  -> ${url}`);
      const response = await fetch(url, { signal: AbortSignal.timeout(60000), redirect: "follow" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const text = await response.text();
      if (text.length < 100000 || text.trimStart().startsWith("<!DOCTYPE html")) {
        throw new Error(`Unexpected dataset content (${text.length} chars)`);
      }
      await fs.writeFile(local, text, "utf8");
      console.log(`Downloaded ${text.length.toLocaleString()} characters.\\n`);
      return text;
    } catch (error) {
      failures.push(`${url}: ${error.message}`);
      console.warn(`     failed: ${error.message}`);
    }
  }
  throw new Error("All Tiny Shakespeare mirrors failed:\\n" + failures.join("\\n") +
    "\\nYou can also manually save input.txt under data/, or retry with --proxy 7897.");
}

function tokenize(text) {
  return text.match(/[A-Za-z]+(?:'[A-Za-z]+)?|\d+|[^\sA-Za-z\d]/gu) || [];
}

function buildVocabulary(tokens) {
  const counts = new Map();
  for (const token of tokens) counts.set(token, (counts.get(token) || 0) + 1);
  const ranked = [...counts.entries()].sort((a, b) => b[1] - a[1]);
  // Reserve vocabulary slots for every punctuation token before filling with frequent words.
  const punctuation = ranked.filter(([t]) => PUNCT_RE.test(t));
  const words = ranked.filter(([t]) => !PUNCT_RE.test(t));
  const vocab = ["<unk>", ...punctuation, ...words]
    .slice(0, VOCAB_SIZE)
    .map((entry, i) => i === 0 ? entry : entry[0]);
  const ids = new Map(vocab.map((t, i) => [t, i]));
  return { vocab, ids, encode: tokens.map(t => ids.get(t) ?? 0) };
}

function makeFeatures(layer, ids, from, to) {
  layer.reset();
  const features = new Array(Math.max(0, to - from - 1));
  const labels = new Uint8Array(features.length);
  // Rebuild recurrent state from the start of this split; each row predicts token t+1.
  for (let t = from; t < to - 1; t++) {
    const h = layer.step(ids[t]);
    const index = t - from;
    features[index] = h;
    labels[index] = PUNCT_RE.test(layerTokenPlaceholder(ids, t + 1)) ? 1 : 0;
  }
  return { features, labels };
}

// Filled by the caller so labels are evaluated against the original token stream.
let tokenById = [];
function layerTokenPlaceholder(ids, index) {
  return tokenById[ids[index]] ?? "";
}

function sigmoid(x) {
  if (x < -30) return 0;
  if (x > 30) return 1;
  return 1 / (1 + Math.exp(-x));
}

function trainHead(features, labels, dim) {
  const w = new Float64Array(dim + 1);
  const m = new Float64Array(dim + 1);
  const v = new Float64Array(dim + 1);
  const positives = labels.reduce((s, x) => s + x, 0);
  const negatives = labels.length - positives;
  const posWeight = Math.min(8, negatives / Math.max(1, positives));
  const lr = 0.025, beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
  let step = 0;
  for (let epoch = 0; epoch < EPOCHS; epoch++) {
    let loss = 0;
    for (let n = 0; n < features.length; n++) {
      const x = features[n], y = labels[n];
      let z = w[dim];
      for (let j = 0; j < dim; j++) z += w[j] * x[j];
      const p = sigmoid(z);
      const weight = y ? posWeight : 1;
      const clipped = Math.max(1e-7, Math.min(1 - 1e-7, p));
      loss += -weight * (y ? Math.log(clipped) : Math.log(1 - clipped));
      const error = (p - y) * weight;
      step++;
      for (let j = 0; j <= dim; j++) {
        const g = j === dim ? error : error * x[j];
        m[j] = beta1 * m[j] + (1 - beta1) * g;
        v[j] = beta2 * v[j] + (1 - beta2) * g * g;
        const mh = m[j] / (1 - Math.pow(beta1, step));
        const vh = v[j] / (1 - Math.pow(beta2, step));
        w[j] -= lr * mh / (Math.sqrt(vh) + eps);
      }
    }
    console.log(`epoch ${String(epoch + 1).padStart(2)}/${EPOCHS}  weighted BCE=${(loss / features.length).toFixed(4)}`);
  }
  return w;
}

function predict(x, w) {
  let z = w[w.length - 1];
  for (let j = 0; j < x.length; j++) z += w[j] * x[j];
  return sigmoid(z);
}

function binaryMetrics(rows) {
  let tp = 0, fp = 0, fn = 0, tn = 0;
  for (const r of rows) {
    if (r.pred && r.actual) tp++;
    else if (r.pred && !r.actual) fp++;
    else if (!r.pred && r.actual) fn++;
    else tn++;
  }
  const precision = tp / Math.max(1, tp + fp);
  const recall = tp / Math.max(1, tp + fn);
  const f1 = 2 * precision * recall / Math.max(1e-12, precision + recall);
  return { precision, recall, f1, accuracy: (tp + tn) / Math.max(1, rows.length), support: tp + fn, tp, fp, fn, tn };
}

function evaluate(features, labels, nextTokens, w, vocab) {
  const rows = features.map((x, i) => ({
    pred: predict(x, w) >= 0.5,
    actual: labels[i] === 1,
    token: nextTokens[i]
  }));
  const overall = binaryMetrics(rows);
  const symbols = [...new Set(vocab.filter(t => PUNCT_RE.test(t) && t !== "<unk>"))].sort();
  const perSymbol = symbols.map(symbol => {
    // One-vs-rest within {this punctuation mark, non-punctuation}; other marks are excluded.
    const subset = rows.filter(r => r.token === symbol || !PUNCT_RE.test(r.token));
    const metrics = binaryMetrics(subset.map(r => ({
      pred: r.pred,
      actual: r.token === symbol
    })));
    return { symbol, ...metrics };
  }).filter(x => x.support > 0);
  return { overall, perSymbol, predictions: rows.length };
}

async function main() {
  console.log("\nKDA punctuation detection · Tiny Shakespeare");
  console.log("Architecture: 1 KDA layer | d=32 | vocab=512 | binary sigmoid head\n");
  const raw = await loadText();
  const tokens = tokenize(raw);
  const { vocab, ids, encode } = buildVocabulary(tokens);
  tokenById = vocab;
  const split = Math.floor(encode.length * TRAIN_RATIO);
  const trainLayer = new KdaLayer(vocab.length, DIM);
  console.log(`Corpus: ${tokens.length.toLocaleString()} tokens | vocab: ${vocab.length}/${VOCAB_SIZE} | train/test: ${split}/${encode.length - split}\n`);
  console.log("Encoding training split through KDA...");
  const train = makeFeatures(trainLayer, encode, 0, split);
  console.log("Encoding test split through KDA...");
  const testLayer = new KdaLayer(vocab.length, DIM);
  const test = makeFeatures(testLayer, encode, split, encode.length);
  console.log("\nTraining binary readout (next token is punctuation?)...");
  const weights = trainHead(train.features, train.labels, DIM);
  const nextTokens = tokens.slice(split + 1);
  const report = evaluate(test.features, test.labels, nextTokens, weights, vocab);\n\n  console.log("\\nEncoding training split through compute-matched diagonal RNN...");\n  const rnnTrain = makeFeatures(new DiagonalRnnLayer(vocab.length, DIM), encode, 0, split);\n  console.log("Encoding test split through diagonal RNN...");\n  const rnnTest = makeFeatures(new DiagonalRnnLayer(vocab.length, DIM), encode, split, encode.length);\n  console.log("\\nTraining RNN binary readout...");\n  const rnnWeights = trainHead(rnnTrain.features, rnnTrain.labels, DIM);\n  const rnnReport = evaluate(rnnTest.features, rnnTest.labels, nextTokens, rnnWeights, vocab);
  const result = {
    generatedAt: new Date().toISOString(),
    dataset: "Tiny Shakespeare (Little Shakespeare)",
    source: "Tiny Shakespeare mirrors (Hugging Face / Karpathy GitHub)",
    config: { vocabSize: VOCAB_SIZE, actualVocabSize: vocab.length, latentDim: DIM, kdaLayers: 1, epochs: EPOCHS, trainRatio: TRAIN_RATIO, threshold: 0.5 },
    corpus: { tokenCount: tokens.length, trainExamples: train.labels.length, testExamples: test.labels.length },
    overall: report.overall,
    perSymbol: report.perSymbol,
    ablation: {
      description: "KDA vs compute-matched diagonal Elman RNN; same data split, embedding dimension, vocabulary, epochs and readout.",
      kda: report.overall,
      diagonalRnn: rnnReport.overall,
      perSymbol: { kda: report.perSymbol, diagonalRnn: rnnReport.perSymbol }
    }
  };
  await fs.mkdir(OUT_DIR, { recursive: true });
  await fs.writeFile(path.join(OUT_DIR, "metrics.json"), JSON.stringify(result, null, 2));
  await fs.writeFile(path.join(OUT_DIR, "model.json"), JSON.stringify({ vocab, weights: [...weights], rnnWeights: [...rnnWeights], config: result.config }, null, 2));
  console.log("\n=== TEST SET: BINARY PUNCTUATION DETECTION ===");
  for (const key of ["precision", "recall", "f1", "accuracy"]) console.log(`${key.padEnd(10)} ${(report.overall[key] * 100).toFixed(2)}%`);
  console.log(`support    ${report.overall.support}`);
  console.log("\n=== PER-PUNCTUATION ONE-VS-REST (mark vs non-punctuation) ===");
  console.log("symbol  precision  recall     F1       support");
  for (const r of report.perSymbol) {
    console.log(`${r.symbol.padEnd(6)}  ${(r.precision * 100).toFixed(1).padStart(7)}%  ${(r.recall * 100).toFixed(1).padStart(7)}%  ${(r.f1 * 100).toFixed(1).padStart(7)}%  ${String(r.support).padStart(8)}`);
  }
  console.log("\n=== ABLATION: KDA vs DIAGONAL RNN ===");
  for (const key of ["precision", "recall", "f1", "accuracy"]) {
    console.log(`${key.padEnd(10)} KDA ${(report.overall[key] * 100).toFixed(2)}% | RNN ${(rnnReport.overall[key] * 100).toFixed(2)}%`);
  }
  console.log("\n=== ABLATION: KDA vs DIAGONAL RNN ===");
  for (const key of ["precision", "recall", "f1", "accuracy"]) {
    console.log(`${key.padEnd(10)} KDA ${(report.overall[key] * 100).toFixed(2)}% | RNN ${(rnnReport.overall[key] * 100).toFixed(2)}%`);
  }
  console.log(`\nSaved results/metrics.json and results/model.json`);
  startServer({ port: PORT, result });
}

main().catch(error => {
  console.error("\nExperiment failed:", error);
  process.exitCode = 1;
});
