// A compact, single-head Kimi Delta Attention recurrent layer.
// Implements S_t = (I - beta k k^T) Diag(alpha) S_(t-1) + beta k v^T
// and o_t = S_t^T q_t. Projections are seeded and fixed; the classifier is trained.
export class KdaLayer {
  constructor(vocabSize, dim = 32, seed = 17) {
    this.dim = dim;
    let state = seed >>> 0;
    const rand = () => {
      state = (1664525 * state + 1013904223) >>> 0;
      return (state / 4294967296) * 2 - 1;
    };
    const scale = Math.sqrt(2 / (vocabSize + dim));
    this.embedding = Array.from({ length: vocabSize }, () =>
      Float64Array.from({ length: dim }, () => rand() * scale));
    const matrix = () => Array.from({ length: dim }, () =>
      Float64Array.from({ length: dim }, () => rand() / Math.sqrt(dim)));
    this.Wq = matrix();
    this.Wk = matrix();
    this.Wv = matrix();
    this.Wa = matrix();
    this.Wb = Float64Array.from({ length: dim }, () => rand() * 0.15);
    this.reset();
  }

  reset() {
    this.S = Array.from({ length: this.dim }, () => new Float64Array(this.dim));
  }

  sigmoid(x) {
    if (x < -30) return 0;
    if (x > 30) return 1;
    return 1 / (1 + Math.exp(-x));
  }

  project(x, W) {
    const out = new Float64Array(this.dim);
    for (let i = 0; i < this.dim; i++) {
      let sum = 0;
      for (let j = 0; j < this.dim; j++) sum += W[i][j] * x[j];
      out[i] = sum;
    }
    return out;
  }

  step(tokenId) {
    const x = typeof tokenId === "number" ? (this.embedding[tokenId] || this.embedding[0]) : tokenId;
    const q = this.project(x, this.Wq);
    const k = this.project(x, this.Wk);
    const v = this.project(x, this.Wv);
    const gateRaw = this.project(x, this.Wa);
    const alpha = new Float64Array(this.dim);
    let betaLogit = 0;
    for (let i = 0; i < this.dim; i++) {
      // Fine-grained, channel-wise forget gate.
      alpha[i] = 0.80 + 0.199 * this.sigmoid(gateRaw[i]);
      betaLogit += this.Wb[i] * x[i];
    }
    const beta = 0.05 + 0.90 * this.sigmoid(betaLogit);

    // Diagonal decay: Diag(alpha) S.
    for (let i = 0; i < this.dim; i++) {
      const row = this.S[i];
      const a = alpha[i];
      for (let j = 0; j < this.dim; j++) row[j] *= a;
    }

    // Delta correction: S <- S - beta * k * (k^T S).
    const kTS = new Float64Array(this.dim);
    for (let j = 0; j < this.dim; j++) {
      let sum = 0;
      for (let i = 0; i < this.dim; i++) sum += k[i] * this.S[i][j];
      kTS[j] = sum;
    }
    for (let i = 0; i < this.dim; i++) {
      const row = this.S[i];
      const correction = beta * k[i];
      for (let j = 0; j < this.dim; j++) row[j] -= correction * kTS[j];
    }

    // Write the current key/value association.
    for (let i = 0; i < this.dim; i++) {
      const row = this.S[i];
      const kv = beta * k[i];
      for (let j = 0; j < this.dim; j++) row[j] += kv * v[j];
    }

    // Read: o = S^T q. RMS normalization keeps the readout scale stable.
    const out = new Float64Array(this.dim);
    let sq = 0;
    for (let j = 0; j < this.dim; j++) {
      let sum = 0;
      for (let i = 0; i < this.dim; i++) sum += this.S[i][j] * q[i];
      out[j] = sum;
      sq += sum * sum;
    }
    const norm = Math.sqrt(sq / this.dim + 1e-6);
    for (let j = 0; j < this.dim; j++) out[j] /= norm;
    return out;
  }
}
