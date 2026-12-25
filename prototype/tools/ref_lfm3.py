"""Independent numpy reference of the LFM3-Omni-2B graph.

Mirrors `llama.cpp` `src/models/lfm3.cpp` (causal decode path) and is written from the source,
not from `engine.blood`, so agreement between the two is evidence about the graph and not just
about shared code. Used to cross-check the Blood engine's logits for the same token ids.

    python3 tools/ref_lfm3.py /home/robert/models/lfm3-omni/LFM3-Omni-2B-Q8_0.gguf

Needs numpy and ~8 GB of RAM. Prints the top-20 next-token candidates and a greedy
continuation for the hardcoded prompt below.
"""
import struct, sys, numpy as np

N_EMBD, N_FF, N_LAYER = 2048, 7680, 24
N_HEAD, N_HEAD_KV, N_HEAD_DIM = 16, 4, 128
N_VOCAB = 128000
EPS = 1e-5
ROPE_BASE, ROPE_BASE_SWA = 1e6, 1e4
SWA, CONV_CACHE = 256, 6

path = sys.argv[1]
f = open(path, 'rb')
f.read(4); struct.unpack('<I', f.read(4))
n_tensors, = struct.unpack('<Q', f.read(8)); n_kv, = struct.unpack('<Q', f.read(8))
def rstr():
    l, = struct.unpack('<Q', f.read(8)); return f.read(l).decode('utf-8', 'replace')
VS = {0:('B',1),1:('b',1),2:('H',2),3:('h',2),4:('I',4),5:('i',4),6:('f',4),7:('?',1),8:('s',0),9:('A',0),10:('Q',8),11:('q',8),12:('d',8)}
kv = {}
tokens = None
for _ in range(n_kv):
    k = rstr(); t, = struct.unpack('<I', f.read(4))
    if t == 9:
        et, = struct.unpack('<I', f.read(4)); l, = struct.unpack('<Q', f.read(8))
        if k == 'tokenizer.ggml.tokens':
            toks = []
            for _ in range(l):
                sl, = struct.unpack('<Q', f.read(8)); toks.append(f.read(sl).decode('utf-8','replace'))
            tokens = toks
        elif et == 8:
            for _ in range(l):
                sl, = struct.unpack('<Q', f.read(8)); f.read(sl)
        else:
            f.read(l*VS[et][1])
    elif t == 8:
        l, = struct.unpack('<Q', f.read(8)); f.read(l)
    else:
        fmt,sz = VS[t]; v, = struct.unpack('<'+fmt, f.read(sz)); kv[k] = v

tensors = {}
for _ in range(n_tensors):
    name = rstr(); nd, = struct.unpack('<I', f.read(4))
    dims = struct.unpack('<%dQ'%nd, f.read(8*nd))
    et, = struct.unpack('<I', f.read(4)); off, = struct.unpack('<Q', f.read(8))
    tensors[name] = (dims, et, off)
alignment = kv.get('general.alignment', 32)
data_start = (f.tell() + alignment - 1)//alignment*alignment
raw = open(path, 'rb')
raw.seek(data_start)

def load(name):
    dims, et, off = tensors[name]
    n = int(np.prod(dims))
    raw.seek(data_start + off)
    if et == 0:
        a = np.frombuffer(raw.read(n*4), dtype='<f4').astype(np.float32)
    elif et == 8:
        nb = n//32
        buf = np.frombuffer(raw.read(nb*34), dtype=np.uint8).reshape(nb, 34)
        scale = buf[:, :2].copy().view('<f2').astype(np.float32).reshape(nb, 1)
        q = buf[:, 2:].copy().view(np.int8).astype(np.float32)
        a = (scale*q).reshape(n)
    else:
        raise SystemExit('type %d' % et)
    # ggml stores ne0 contiguous: tensor is [rows=dims[1..], cols=dims[0]]
    return a.reshape(-1, dims[0])

def rmsnorm(x, w):
    # 1-D: mean over the feature axis. 2-D [heads, head_dim]: per head.
    if x.ndim == 1:
        return x / np.sqrt((x*x).mean() + EPS) * w
    m = (x*x).mean(axis=-1, keepdims=True)
    return x / np.sqrt(m + EPS) * w

def rope(x, cos, sin):
    # x: [n_heads, 128]; NEOX pairing: element i rotates against element i + 64
    half = x.shape[-1]//2
    x0 = x[:, :half].copy(); x1 = x[:, half:].copy()
    x[:, :half] = x0*cos - x1*sin
    x[:, half:] = x0*sin + x1*cos
    return x

def is_attn(il): return il >= 2 and il % 2 == 0
def is_swa(il): return is_attn(il) and il % 4 == 0

tok_embd = load('token_embd.weight')     # [128000, 2048]
out_norm = load('output_norm.weight')[0]
rope_freqs = load('rope_freqs.weight')[0]

def inv_freq(base): return base ** (-2.0*np.arange(64, dtype=np.float32)/N_HEAD_DIM)
IF, IFS = inv_freq(ROPE_BASE), inv_freq(ROPE_BASE_SWA)

L = {}
for il in range(N_LAYER):
    L[il] = {
        'attn_norm': load(f'blk.{il}.attn_norm.weight')[0],
        'ffn_norm': load(f'blk.{il}.ffn_norm.weight')[0],
        'post_attn': load(f'blk.{il}.post_attention_norm.weight')[0],
        'post_ffn': load(f'blk.{il}.post_ffw_norm.weight')[0],
        'gate': load(f'blk.{il}.ffn_gate.weight'),
        'up': load(f'blk.{il}.ffn_up.weight'),
        'down': load(f'blk.{il}.ffn_down.weight'),
    }
    if is_attn(il):
        L[il].update({
            'wq': load(f'blk.{il}.attn_q.weight'),
            'wk': load(f'blk.{il}.attn_k.weight'),
            'wv': load(f'blk.{il}.attn_v.weight'),
            'wo': load(f'blk.{il}.attn_output.weight'),
            'wg': load(f'blk.{il}.attn_gate.weight'),
            'qn': load(f'blk.{il}.attn_q_norm.weight')[0],
            'kn': load(f'blk.{il}.attn_k_norm.weight')[0],
        })
    else:
        L[il].update({
            'cw': load(f'blk.{il}.shortconv.conv.weight'),   # [2048, 7]
            'cin': load(f'blk.{il}.shortconv.in_proj.weight'),
            'cout': load(f'blk.{il}.shortconv.out_proj.weight'),
        })

CTX = 64
kcache = {il: np.zeros((CTX, N_HEAD_KV, N_HEAD_DIM), dtype=np.float32) for il in range(N_LAYER)}
vcache = {il: np.zeros((CTX, N_HEAD_KV, N_HEAD_DIM), dtype=np.float32) for il in range(N_LAYER)}
convstate = {il: np.zeros((CONV_CACHE, N_EMBD), dtype=np.float32) for il in range(N_LAYER)}

def forward(tok, pos):
    x = tok_embd[tok].copy()
    for il in range(N_LAYER):
        W = L[il]
        residual = x.copy()
        xn = rmsnorm(x, W['attn_norm'])
        if is_attn(il):
            q = W['wq'] @ xn                                   # 2048
            k = W['wk'] @ xn                                   # 512
            v = W['wv'] @ xn
            gate = 1.0/(1.0+np.exp(-(W['wg'] @ xn)))           # 16
            swa = is_swa(il)
            base_inv = IFS if swa else IF
            ff = np.ones(64, dtype=np.float32) if swa else rope_freqs
            ang = pos * base_inv / ff
            cos, sin = np.cos(ang), np.sin(ang)
            qh = q.reshape(N_HEAD, N_HEAD_DIM)
            qh = rope(rmsnorm(qh, W['qn']), cos, sin)
            kh = k.reshape(N_HEAD_KV, N_HEAD_DIM)
            kh = rope(rmsnorm(kh, W['kn']), cos, sin)
            kcache[il][pos] = kh
            vcache[il][pos] = v.reshape(N_HEAD_KV, N_HEAD_DIM)
            first = max(0, pos + 1 - SWA) if swa else 0
            group = N_HEAD // N_HEAD_KV
            out = np.zeros((N_HEAD, N_HEAD_DIM), dtype=np.float32)
            for h in range(N_HEAD):
                hk = h // group
                scores = (kcache[il][first:pos+1, hk] @ qh[h]) / np.sqrt(N_HEAD_DIM)
                scores = np.exp(scores - scores.max())
                scores /= scores.sum()
                out[h] = scores @ vcache[il][first:pos+1, hk]
            out = out.reshape(-1) * np.repeat(gate, N_HEAD_DIM)
            sub = W['wo'] @ out
        else:
            bcx = W['cin'] @ xn
            b, c, xx = bcx[:N_EMBD], bcx[N_EMBD:2*N_EMBD], bcx[2*N_EMBD:]
            cur = b*xx
            window = np.vstack([convstate[il], cur[None, :]])       # [7, 2048]
            conv_out = np.einsum('jc,jc->c', window, W['cw'].T)      # cw is [2048,7]
            y = c*conv_out
            convstate[il] = window[1:].copy()
            sub = W['cout'] @ y
        x = residual + rmsnorm(sub, W['post_attn'])
        h = rmsnorm(x, W['ffn_norm'])
        g = (W['gate'] @ h) / (1.0 + np.exp(-(W['gate'] @ h)))
        u = W['up'] @ h
        d = W['down'] @ (g*u)
        x = x + rmsnorm(d, W['post_ffn'])
    xf = rmsnorm(x, out_norm)
    return tok_embd @ xf

# "The capital of France is" — override to compare other prompts
prompt = [int(t) for t in (sys.argv[2].split(',') if len(sys.argv) > 2 else ['597','5205','302','3980','355'])]
logits = None
for i, t in enumerate(prompt):
    logits = forward(t, i)
top = np.argsort(-logits)[:20]
print('reference logits[0..4]:', logits[:4])
print('reference top-20 (id, token, logit, gap):')
for i in top:
    print('   %6d %-12r %10.4f %8.4f' % (int(i), tokens[i], float(logits[i]), float(logits[top[0]]-logits[i])))
nxt = int(top[0])
print('greedy:', end=' ')
pos = len(prompt)
out = []
for step in range(8):
    out.append(tokens[nxt])
    logits = forward(nxt, pos)
    pos += 1
    nxt = int(np.argmax(logits))
out.append(tokens[nxt])
print(''.join(out))
