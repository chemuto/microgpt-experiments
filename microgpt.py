"""
The most atomic way to train and inference a GPT in pure, dependency-free Python.
This file is the complete algorithm.
Everything else is just efficiency.

Based on @karpathy's microGPT.
Save/load and CLI added for experimentation.
"""

import json     # json.dump, json.load — for saving/loading model weights
import os       # os.path.exists
import math     # math.log, math.exp
import random   # random.seed, random.choices, random.gauss, random.shuffle
import sys      # sys.argv — for command line arguments

# ============================================================================
# Autograd engine — the foundation of learning
# ============================================================================
# Every number in the model is wrapped in a Value object. This lets us:
# 1. Compute results normally (forward pass)
# 2. Automatically compute gradients (backward pass) via the chain rule

class Value:
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data, children=(), local_grads=()):
        self.data = data                # scalar value (forward pass result)
        self.grad = 0                   # derivative of loss w.r.t. this node (backward pass)
        self._children = children       # parent nodes in the computation graph
        self._local_grads = local_grads # local derivatives (chain rule pieces)

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, other): return Value(self.data**other, (self,), (other * self.data**(other-1),))
    def log(self): return Value(math.log(self.data), (self,), (1/self.data,))
    def exp(self): return Value(math.exp(self.data), (self,), (math.exp(self.data),))
    def relu(self): return Value(max(0, self.data), (self,), (float(self.data > 0),))
    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * other**-1
    def __rtruediv__(self, other): return other * self**-1

    def backward(self):
        # Topological sort: order nodes so each node comes after its children
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        # Walk backwards: propagate gradients from loss to all parameters
        self.grad = 1
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad

# ============================================================================
# Model architecture — a GPT in pure Python
# ============================================================================
# Follows GPT-2 with minor simplifications:
#   - RMSNorm instead of LayerNorm
#   - No biases
#   - ReLU instead of GeLU

def linear(x, w):
    """Matrix-vector multiply: w @ x. Each row of w is dot-producted with x."""
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]

def softmax(logits):
    """Convert raw scores into probabilities that sum to 1."""
    max_val = max(val.data for val in logits)
    exps = [(val - max_val).exp() for val in logits]
    total = sum(exps)
    return [e / total for e in exps]

def rmsnorm(x):
    """Root Mean Square normalization — stabilizes training."""
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]

def gpt(token_id, pos_id, keys, values, state_dict, n_layer, n_head, head_dim):
    """
    One step of the GPT: given a token and its position, predict logits for the next token.
    Uses KV-cache (keys/values lists) so previous tokens don't need recomputation.
    """
    # Step 1: Combine token embedding + position embedding
    tok_emb = state_dict['wte'][token_id]
    pos_emb = state_dict['wpe'][pos_id]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]
    x = rmsnorm(x)

    for li in range(n_layer):
        # --- Multi-head self-attention ---
        x_residual = x
        x = rmsnorm(x)
        q = linear(x, state_dict[f'layer{li}.attn_wq'])  # Query: "what am I looking for?"
        k = linear(x, state_dict[f'layer{li}.attn_wk'])  # Key: "what do I contain?"
        v = linear(x, state_dict[f'layer{li}.attn_wv'])  # Value: "what info do I provide?"
        keys[li].append(k)
        values[li].append(v)
        x_attn = []
        for h in range(n_head):
            hs = h * head_dim
            q_h = q[hs:hs+head_dim]
            k_h = [ki[hs:hs+head_dim] for ki in keys[li]]
            v_h = [vi[hs:hs+head_dim] for vi in values[li]]
            # Attention scores: how relevant is each previous token?
            attn_logits = [sum(q_h[j] * k_h[t][j] for j in range(head_dim)) / head_dim**0.5 for t in range(len(k_h))]
            attn_weights = softmax(attn_logits)
            # Weighted sum of values
            head_out = [sum(attn_weights[t] * v_h[t][j] for t in range(len(v_h))) for j in range(head_dim)]
            x_attn.extend(head_out)
        x = linear(x_attn, state_dict[f'layer{li}.attn_wo'])
        x = [a + b for a, b in zip(x, x_residual)]  # Residual connection

        # --- Feed-forward MLP ---
        x_residual = x
        x = rmsnorm(x)
        x = linear(x, state_dict[f'layer{li}.mlp_fc1'])
        x = [xi.relu() for xi in x]                      # Non-linearity
        x = linear(x, state_dict[f'layer{li}.mlp_fc2'])
        x = [a + b for a, b in zip(x, x_residual)]       # Residual connection

    # Final projection: from embedding space to vocabulary probabilities
    logits = linear(x, state_dict['lm_head'])
    return logits

# ============================================================================
# Data loading
# ============================================================================

def load_data(path='input.txt'):
    """Download and load the dataset. Returns list of documents (strings)."""
    if not os.path.exists(path):
        import urllib.request
        names_url = 'https://raw.githubusercontent.com/karpathy/makemore/refs/heads/master/names.txt'
        print(f"Downloading dataset to {path}...")
        urllib.request.urlretrieve(names_url, path)
    docs = [l.strip() for l in open(path).read().strip().split('\n') if l.strip()]
    return docs

def build_vocab(docs):
    """Build character-level vocabulary from documents. Returns (uchars, BOS, vocab_size)."""
    uchars = sorted(set(''.join(docs)))
    BOS = len(uchars)
    vocab_size = len(uchars) + 1  # +1 for BOS token
    return uchars, BOS, vocab_size

# ============================================================================
# Parameter initialization
# ============================================================================

def init_params(vocab_size, n_embd=16, n_head=4, n_layer=1, block_size=16, seed=42):
    """Create all model parameters with random initialization."""
    random.seed(seed)
    head_dim = n_embd // n_head
    matrix = lambda nout, nin, std=0.08: [[Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)]

    state_dict = {
        'wte': matrix(vocab_size, n_embd),
        'wpe': matrix(block_size, n_embd),
        'lm_head': matrix(vocab_size, n_embd),
    }
    for i in range(n_layer):
        state_dict[f'layer{i}.attn_wq'] = matrix(n_embd, n_embd)
        state_dict[f'layer{i}.attn_wk'] = matrix(n_embd, n_embd)
        state_dict[f'layer{i}.attn_wv'] = matrix(n_embd, n_embd)
        state_dict[f'layer{i}.attn_wo'] = matrix(n_embd, n_embd)
        state_dict[f'layer{i}.mlp_fc1'] = matrix(4 * n_embd, n_embd)
        state_dict[f'layer{i}.mlp_fc2'] = matrix(n_embd, 4 * n_embd)

    params = [p for mat in state_dict.values() for row in mat for p in row]
    return state_dict, params

# ============================================================================
# Save / Load — persist the trained model to disk
# ============================================================================

WEIGHTS_FILE = 'weights.json'

def save_model(state_dict, uchars, config, path=WEIGHTS_FILE):
    """Save model weights and metadata to a JSON file."""
    # Convert Value objects to plain floats
    serialized = {}
    for name, matrix in state_dict.items():
        serialized[name] = [[v.data for v in row] for row in matrix]

    data = {
        'config': config,
        'vocab': uchars,
        'weights': serialized,
    }
    with open(path, 'w') as f:
        json.dump(data, f)
    print(f"Model saved to {path} ({os.path.getsize(path) / 1024:.1f} KB)")

def load_model(path=WEIGHTS_FILE):
    """Load model weights from a JSON file. Returns (state_dict, params, uchars, config)."""
    with open(path) as f:
        data = json.load(f)

    config = data['config']
    uchars = data['vocab']

    # Reconstruct Value objects from plain floats
    state_dict = {}
    for name, matrix in data['weights'].items():
        state_dict[name] = [[Value(v) for v in row] for row in matrix]

    params = [p for mat in state_dict.values() for row in mat for p in row]
    print(f"Model loaded from {path} ({len(params)} params)")
    return state_dict, params, uchars, config

# ============================================================================
# Training
# ============================================================================

def train(num_steps=1000):
    """Train the model from scratch and save weights."""
    random.seed(42)

    # Data
    docs = load_data()
    random.shuffle(docs)
    uchars, BOS, vocab_size = build_vocab(docs)
    print(f"num docs: {len(docs)}, vocab size: {vocab_size}")

    # Model config
    config = {'n_embd': 16, 'n_head': 4, 'n_layer': 1, 'block_size': 16}
    n_embd, n_head, n_layer, block_size = config['n_embd'], config['n_head'], config['n_layer'], config['block_size']
    head_dim = n_embd // n_head

    # Initialize parameters
    state_dict, params = init_params(vocab_size, **config)
    print(f"num params: {len(params)}")

    # Adam optimizer buffers
    learning_rate, beta1, beta2, eps_adam = 0.01, 0.85, 0.99, 1e-8
    m = [0.0] * len(params)
    v = [0.0] * len(params)

    # Training loop
    for step in range(num_steps):
        # Tokenize one document: surround with BOS on both sides
        doc = docs[step % len(docs)]
        tokens = [BOS] + [uchars.index(ch) for ch in doc] + [BOS]
        n = min(block_size, len(tokens) - 1)

        # Forward pass: predict each next token
        keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
        losses = []
        for pos_id in range(n):
            token_id, target_id = tokens[pos_id], tokens[pos_id + 1]
            logits = gpt(token_id, pos_id, keys, values, state_dict, n_layer, n_head, head_dim)
            probs = softmax(logits)
            loss_t = -probs[target_id].log()
            losses.append(loss_t)
        loss = (1 / n) * sum(losses)

        # Backward pass: compute gradients
        loss.backward()

        # Adam optimizer: update parameters
        lr_t = learning_rate * (1 - step / num_steps)
        for i, p in enumerate(params):
            m[i] = beta1 * m[i] + (1 - beta1) * p.grad
            v[i] = beta2 * v[i] + (1 - beta2) * p.grad ** 2
            m_hat = m[i] / (1 - beta1 ** (step + 1))
            v_hat = v[i] / (1 - beta2 ** (step + 1))
            p.data -= lr_t * m_hat / (v_hat ** 0.5 + eps_adam)
            p.grad = 0

        print(f"step {step+1:4d} / {num_steps:4d} | loss {loss.data:.4f}")

    # Save the trained model
    save_model(state_dict, uchars, config)
    return state_dict, uchars, config

# ============================================================================
# Inference — generate new text from a trained model
# ============================================================================

def generate(num_samples=20, temperature=0.5):
    """Load a trained model and generate new names."""
    if not os.path.exists(WEIGHTS_FILE):
        print(f"No trained model found ({WEIGHTS_FILE}). Run training first:")
        print("  uv run microgpt-train")
        return

    state_dict, params, uchars, config = load_model()
    n_layer, n_head, block_size = config['n_layer'], config['n_head'], config['block_size']
    head_dim = config['n_embd'] // n_head
    BOS = len(uchars)
    vocab_size = len(uchars) + 1

    print(f"\n--- generating {num_samples} names (temperature={temperature}) ---")
    for sample_idx in range(num_samples):
        keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
        token_id = BOS
        sample = []
        for pos_id in range(block_size):
            logits = gpt(token_id, pos_id, keys, values, state_dict, n_layer, n_head, head_dim)
            probs = softmax([l / temperature for l in logits])
            token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]
            if token_id == BOS:
                break
            sample.append(uchars[token_id])
        print(f"  {sample_idx+1:2d}: {''.join(sample)}")

# ============================================================================
# CLI — run from command line
# ============================================================================

def main():
    usage = """
Usage:
  uv run microgpt-train            Train the model (saves weights to weights.json)
  uv run microgpt-generate          Generate names from a trained model
"""
    print(usage.strip())

if __name__ == '__main__':
    if len(sys.argv) < 2:
        main()
        print("\nRunning full pipeline: train + generate...\n")
        train()
        generate()
    elif sys.argv[1] == 'train':
        steps = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
        train(num_steps=steps)
    elif sys.argv[1] == 'generate':
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
        temp = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
        generate(num_samples=n, temperature=temp)
    else:
        main()
