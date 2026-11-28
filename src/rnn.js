// Compute-matched diagonal Elman RNN baseline.
// State is a d x d bank of independent diagonal recurrent channels.
// Each token updates every state cell, keeping O(d^2) recurrent work per token.
export class DiagonalRnnLayer {
  constructor(vocabSize, dim = 32, seed = 17) {
    this.dim = dim;
    let state = (seed + 101) >>> 0;
    const rand = () => {
      state = (1664525 * state + 1013904223) >>> 0;
      return (state / 4294967296) * 2 - 1;
    };
    const scale = Math.sqrt(2 / (vocabSize + dim));
    this.embedding = Array.from({ length: vocabSize }, () =>
      Float64Array.from({ length: dim }, () => rand() * scale));
    this.inputA = Float64Array.from({ length: dim }, () => rand() / Math.sqrt(dim));
    this.inputB = Array.from({ length: dim }, () =>
      Float64Array.from({ length: dim }, () => rand() / Math.sqrt(dim)));
    this.recurrent = Float64Array.from({ length: dim }, () => 0.35 + 0.25 * (rand() + 1) / 2);
    this.gate = Float64Array.from({ length: dim }, () => 0.35 + 0.30 * (rand() + 1) / 2);
    this.reset();
  }

  reset() {
    this.H = Array.from({ length: this.dim }, () => new Float64Array(this.dim));
  }

  step(tokenId) {
    const x = typeof tokenId === "number" ? (this.embedding[tokenId] || this.embedding[0]) : tokenId;
    const a = new Float64Array(this.dim);
    for (let i = 0; i < this.dim; i++) {
      let sum = 0;
      for (let k = 0; k < this.dim; k++) sum += this.inputB[i][k] * x[k];
      a[i] = Math.tanh(sum);
    }
    // Elman-style recurrent update with a diagonal recurrent operator.
    // The outer product supplies token-dependent input to all d*d state cells.
    for (let i = 0; i < this.dim; i++) {
      const row = this.H[i];
      const input = this.inputA[i] * a[i];
      const retain = this.recurrent[i];
      const update = this.gate[i];
      for (let j = 0; j < this.dim; j++) {
        const candidate = Math.tanh(retain * row[j] + input * x[j]);
        row[j] = (1 - update) * row[j] + update * candidate;
      }
    }
    // Pool the matrix state into a d-dimensional readout.
    const out = new Float64Array(this.dim);
    for (let j = 0; j < this.dim; j++) {
      let sum = 0;
      for (let i = 0; i < this.dim; i++) sum += this.H[i][j];
      out[j] = sum / Math.sqrt(this.dim);
    }
    return out;
  }
}
