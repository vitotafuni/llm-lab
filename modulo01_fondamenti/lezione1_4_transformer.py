"""
==============================================================================
 LEZIONE 1.4 — IL MINI-TRANSFORMER COMPLETO
==============================================================================
Da lezione 1.3 (una testa di attention) a un vero blocco Transformer, in piccolo.

I QUATTRO INGREDIENTI NUOVI
---------------------------
1) EMBEDDING DI POSIZIONE: l'attention non sa l'ORDINE; sommiamo a ogni token
   un vettore che dipende dalla sua posizione. Cosi' "il re ama la regina" e
   "la regina ama il re" diventano distinguibili.
2) MULTI-HEAD ATTENTION: H teste in parallelo, ognuna sul suo sotto-spazio;
   teste diverse imparano relazioni diverse, poi si concatenano.
3) FEED-FORWARD (MLP): dopo l'attention, ogni posizione passa per una rete a
   2 strati con ReLU. Gran parte della CONOSCENZA vive in questi pesi.
4) RESIDUI + NORM: ogni sotto-blocco e' x -> x + blocco(norm(x)). Il "+x"
   fa passare l'informazione e rende addestrabili reti profonde: e' cio' che
   permette di IMPILARE molti blocchi. La PROFONDITA' abilita il ragionamento.

NOTA TECNICA (perche' questa versione impara)
---------------------------------------------
Tutto il forward, ATTENTION e NORM COMPRESE, e' costruito con operazioni del
mini-autograd (classe T): il gradiente fluisce fino agli embedding. Se anche
solo l'attention fosse calcolata fuori dal grafo, il backward si spezzerebbe.

LEZIONE DI DEBUGGING (un bug vero trovato costruendo questo file)
----------------------------------------------------------------
All'inizio la loss restava piatta a ~2.5 e le predizioni erano identiche per
input diversi. Il colpevole: il metodo backward() faceva
'self.grad = np.ones_like(...)' sovrascrivendo il gradiente della
cross-entropy (dl) che avevamo impostato dall'esterno. Risultato: il modello
ottimizzava 'sum(logits)' invece della loss vera. La diagnosi e' arrivata col
GRADIENT CHECK: confrontare il gradiente analitico (dal backward) con quello
numerico (differenze finite). Quando non combaciano, il backward ha un bug.
E' lo strumento numero uno per validare un autograd fatto a mano.
Morale: 'backward(seed=False)' quando il gradiente di partenza e' gia' dato.

Giocattolo (D=24, L=2, H=2) ma STRUTTURALMENTE un Transformer: da qui a GPT
cambia solo la scala.
==============================================================================
"""
import numpy as np
np.random.seed(0)

class T:
    def __init__(self, data, parents=()):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._back = lambda: None
        self._parents = parents
    def __add__(self, o):
        o = o if isinstance(o, T) else T(o)
        out = T(self.data + o.data, (self, o))
        def back():
            self.grad += _unbroad(out.grad, self.data.shape)
            o.grad    += _unbroad(out.grad, o.data.shape)
        out._back = back; return out
    def __mul__(self, o):
        o = o if isinstance(o, T) else T(o)
        out = T(self.data * o.data, (self, o))
        def back():
            self.grad += _unbroad(out.grad * o.data, self.data.shape)
            o.grad    += _unbroad(out.grad * self.data, o.data.shape)
        out._back = back; return out
    def matmul(self, o):
        out = T(self.data @ o.data, (self, o))
        def back():
            ga = out.grad @ np.swapaxes(o.data, -1, -2)
            gb = np.swapaxes(self.data, -1, -2) @ out.grad
            self.grad += _unbroad(ga, self.data.shape)
            o.grad    += _unbroad(gb, o.data.shape)
        out._back = back; return out
    def relu(self):
        out = T(np.maximum(0, self.data), (self,))
        def back(): self.grad += (self.data > 0) * out.grad
        out._back = back; return out
    def softmax_lastaxis(self, masked=None):
        z = self.data
        if masked is not None: z = np.where(masked, -1e4, z)
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z); s = e / e.sum(axis=-1, keepdims=True)
        out = T(s, (self,))
        def back():
            g = out.grad; dot = (g*s).sum(axis=-1, keepdims=True)
            self.grad += s * (g - dot)
        out._back = back; return out
    def layernorm_lastaxis(self):
        x = self.data
        mu = x.mean(axis=-1, keepdims=True); var = x.var(axis=-1, keepdims=True)
        sd = np.sqrt(var + 1e-5); norm = (x - mu)/sd
        out = T(norm, (self,)); Dd = x.shape[-1]
        def back():
            g = out.grad
            dvar = (g*(x-mu)*-0.5*(var+1e-5)**-1.5).sum(axis=-1, keepdims=True)
            dmu = (g*-1/sd).sum(axis=-1, keepdims=True) + dvar*(-2*(x-mu)).mean(axis=-1, keepdims=True)
            self.grad += g/sd + dvar*2*(x-mu)/Dd + dmu/Dd
        out._back = back; return out
    def reshape(self, *shape):
        out = T(self.data.reshape(*shape), (self,)); old = self.data.shape
        def back(): self.grad += out.grad.reshape(old)
        out._back = back; return out
    def transpose(self, *axes):
        out = T(self.data.transpose(*axes), (self,)); inv = np.argsort(axes)
        def back(): self.grad += out.grad.transpose(*inv)
        out._back = back; return out
    def backward(self, seed=True):
        topo, seen = [], set()
        def build(n):
            if id(n) in seen: return
            seen.add(id(n))
            for p in n._parents: build(p)
            topo.append(n)
        build(self)
        # seed=True: parti da gradiente unitario (per uno scalare).
        # seed=False: usa il gradiente GIA' impostato in self.grad dall'esterno
        # (es. dl della cross-entropy). NON sovrascriverlo!
        if seed:
            self.grad = np.ones_like(self.data)
        for n in reversed(topo): n._back()

def _unbroad(grad, shape):
    while grad.ndim > len(shape): grad = grad.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and grad.shape[i] != 1: grad = grad.sum(axis=i, keepdims=True)
    return grad
def softmax_np(z):
    z = z - z.max(axis=-1, keepdims=True); e = np.exp(z); return e/e.sum(axis=-1, keepdims=True)

FRASI = [
    "il re ama la regina", "la regina ama il re",
    "il principe segue il re", "la principessa segue la regina",
    "il cane insegue il gatto", "il gatto insegue il topo",
]
VOCAB = sorted(set(" ".join(FRASI).split()))
TOK2ID = {t:i for i,t in enumerate(VOCAB)}; ID2TOK={i:t for t,i in TOK2ID.items()}
V = len(VOCAB); L_SEQ = 5

def fai_dati():
    Xs, Ys = [], []
    for f in FRASI:
        ids = [TOK2ID[w] for w in f.split()]
        for i in range(1, len(ids)):
            Xs.append([0]*(L_SEQ-i) + ids[:i]); Ys.append(ids[i])
    return np.array(Xs), np.array(Ys)
X, Y = fai_dati()

D, H, L, Fdim = 24, 2, 2, 48; Dh = D//H
def par(*s, sc=0.1): return T(np.random.randn(*s)*sc)
E = par(V, D); POS = par(L_SEQ, D)
blocchi = [{
    "Wq":par(D,D),"Wk":par(D,D),"Wv":par(D,D),"Wo":par(D,D),
    "W1":par(D,Fdim),"b1":par(Fdim,sc=0.0),"W2":par(Fdim,D),"b2":par(D,sc=0.0),
} for _ in range(L)]
Wout = par(D, V)
PARAMS = [E, POS, Wout] + [p for b in blocchi for p in b.values()]
MASK = np.triu(np.ones((L_SEQ, L_SEQ)), k=1).astype(bool)

def blocco_forward(x, b, N):
    xn = x.layernorm_lastaxis()
    q = xn.matmul(b["Wq"]); k = xn.matmul(b["Wk"]); v = xn.matmul(b["Wv"])
    def heads(t): return t.reshape(N, L_SEQ, H, Dh).transpose(0,2,1,3)
    qh, kh, vh = heads(q), heads(k), heads(v)
    scores = qh.matmul(kh.transpose(0,1,3,2)) * (1.0/np.sqrt(Dh))
    a = scores.softmax_lastaxis(masked=MASK[None,None,:,:])
    out = a.matmul(vh).transpose(0,2,1,3).reshape(N, L_SEQ, D)
    x = x + out.matmul(b["Wo"])
    xn2 = x.layernorm_lastaxis()
    h = (xn2.matmul(b["W1"]) + b["b1"]).relu()
    x = x + (h.matmul(b["W2"]) + b["b2"])
    return x

def forward(Xb):
    N = Xb.shape[0]
    xroot = T(E.data[Xb]) + POS.reshape(1, L_SEQ, D)
    x = xroot
    for b in blocchi: x = blocco_forward(x, b, N)
    x = x.layernorm_lastaxis()   # final norm (standard nei Transformer)
    last = T(x.data[:, -1, :], (x,))
    def back_last():
        g = np.zeros_like(x.data); g[:, -1, :] = last.grad; x.grad += g
    last._back = back_last
    logits = last.matmul(Wout)
    return logits, xroot

def predici(parole_ctx, k=3):
    ids = [TOK2ID[w] for w in parole_ctx][:L_SEQ]
    ids = [0]*(L_SEQ-len(ids)) + ids
    logits, _ = forward(np.array([ids]))
    p = softmax_np(logits.data[0]); top = np.argsort(p)[::-1][:k]
    return [(ID2TOK[j], round(float(p[j]),2)) for j in top]

def train(passi=2000, lr=0.02):
    N = len(X)
    # --- Adam: medie mobili di gradiente (m) e gradiente^2 (v) per parametro.
    # Normalizza ogni peso per la sua scala -> training stabile senza tarare a
    # mano il learning rate. E' l'ottimizzatore standard dei Transformer veri.
    mom = [np.zeros_like(p.data) for p in PARAMS]
    vel = [np.zeros_like(p.data) for p in PARAMS]
    b1, b2, eps = 0.9, 0.999, 1e-8
    for step in range(1, passi+1):
        for p in PARAMS: p.grad = np.zeros_like(p.data)
        logits, xroot = forward(X)
        probs = softmax_np(logits.data)
        loss = -np.log(probs[np.arange(N), Y]+1e-9).mean()
        dl = probs.copy(); dl[np.arange(N), Y] -= 1; dl /= N
        logits.grad = dl; logits.backward(seed=False)
        np.add.at(E.grad, X, xroot.grad)
        for i, p in enumerate(PARAMS):
            g = p.grad
            mom[i] = b1*mom[i] + (1-b1)*g
            vel[i] = b2*vel[i] + (1-b2)*(g*g)
            mhat = mom[i]/(1-b1**step); vhat = vel[i]/(1-b2**step)
            p.data -= lr * mhat/(np.sqrt(vhat)+eps)
        if step % 200 == 0 or step == 1:
            print(f"passo {step:4d}   loss = {loss:.4f}")

def gradient_check(idx_list=None):
    """Valida il backward: confronta gradiente ANALITICO (autograd) e NUMERICO
    (differenze finite) su alcuni pesi. Se non combaciano, il backward ha un bug.
    E' lo strumento che ci ha fatto trovare il bug del seed."""
    def full_loss():
        lg,_=forward(X); pr=softmax_np(lg.data); N=len(X)
        return -np.log(pr[np.arange(N),Y]+1e-9).mean()
    for p in PARAMS: p.grad=np.zeros_like(p.data)
    lg,xr=forward(X); pr=softmax_np(lg.data); N=len(X)
    dl=pr.copy(); dl[np.arange(N),Y]-=1; dl/=N
    lg.grad=dl; lg.backward(seed=False); np.add.at(E.grad, X, xr.grad)
    eps=1e-5; print("  peso        analitico    numerico    ok")
    for nome,W,idx in [("Wout",Wout,(0,0)), ("Wq[0]",blocchi[0]["Wq"],(3,3)),
                       ("W1[0]",blocchi[0]["W1"],(2,2))]:
        an=W.grad[idx]
        W.data[idx]+=eps; Lp=full_loss(); W.data[idx]-=2*eps; Lm=full_loss(); W.data[idx]+=eps
        gn=(Lp-Lm)/(2*eps)
        print(f"  {nome:10s} {an:+.5f}    {gn:+.5f}   {np.isclose(an,gn,atol=1e-3)}")


if __name__ == "__main__":
    n = sum(p.data.size for p in PARAMS)
    print(f"Transformer: V={V} D={D} teste={H} blocchi={L} | parametri={n}\n")
    print("--- GRADIENT CHECK (validazione del backward) ---")
    gradient_check()
    print("\n--- TRAINING ---"); train()
    print("\n--- TEST: l'ORDINE conta? (stesse parole, ordine diverso) ---")
    print("dopo 'il re ama la'    :", predici(["il","re","ama","la"]))
    print("dopo 'la regina ama il':", predici(["la","regina","ama","il"]))
    print("dopo 'il cane insegue il' :", predici(["il","cane","insegue","il"]))
    print("dopo 'il gatto insegue il':", predici(["il","gatto","insegue","il"]))
    print("\nSe le righe predicono token sensati, il modello usa POSIZIONE e")
    print("attention multi-head per distinguere frasi con le stesse parole.")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# Prova a risolverli modificando questo file (o una copia). Le soluzioni non
# sono fornite: l'obiettivo e' sperimentare e osservare i numeri.
#
# 1. (base) Esegui gradient_check() dopo aver introdotto DI PROPOSITO un bug
#    (es. togli il /sqrt(Dh)). Il check lo becca? Questo e' il workflow reale.
# 2. (medio) Togli gli embedding di posizione (POS=0 fisso): le frasi
#    'il re ama la' e 'la regina ama il' diventano indistinguibili? Verifica.
# 3. (sfida) Porta L da 2 a 3 blocchi. La loss migliora? E i tempi? Discuti
#    il trade-off profondita'/costo su un task cosi' piccolo.
#
# ==============================================================================
