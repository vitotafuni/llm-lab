"""
==============================================================================
 LEZIONE 6.2 — IL TUO LLM, SENZA VINCOLI
==============================================================================

IL PUNTO DI ARRIVO DEL LABORATORIO
----------------------------------
Ventiquattro lezioni per capire i meccanismi, una per attraversare il ponte
(lezione 6.1). Questa e' la ricetta completa: un GPT vero e proprio -- blocchi
Transformer causali multi-testa, come la lezione 1.4 ma in PyTorch e scalabile
-- addestrabile su QUALUNQUE corpus di testo tu gli dia. Il tuo LLM.

LE DUE MODALITA' DI QUESTO FILE
-------------------------------
1) SMOKE TEST (senza argomenti): si addestra sul corpus giocattolo del
   laboratorio, a livello di carattere, in ~1 minuto su CPU. Serve a
   verificare che TUTTO l'ingranaggio funzioni (e' cio' che esegue la CI).

     python3 lezione6_2_il_tuo_llm.py

2) MODALITA' VERA (sul tuo PC, meglio se con GPU): dagli un file di testo
   qualunque e un preset di taglia, e addestra il TUO modello:

     python3 lezione6_2_il_tuo_llm.py --corpus racconti.txt --preset 10M
     python3 lezione6_2_il_tuo_llm.py --genera checkpoints/modello.pt

DA DOVE PRENDERE UN CORPUS (la parte facile, ricordi?)
------------------------------------------------------
- TinyStories (~2 GB): storie semplici; gia' a 10-30M parametri il modello
  produce storielle coerenti. IL punto di partenza consigliato.
- Wikipedia italiana (dump), OSCAR/CulturaX (italiano web).
- Qualunque .txt: i Promessi Sposi, i tuoi appunti, il codice del laboratorio.

QUANTO COSTA? (le formule della lezione 4.1 applicate a te stesso)
-----------------------------------------------------------------
All'avvio, questo script stampa il "piano di volo" del preset scelto:
parametri, token Chinchilla-ottimali (~20 per parametro), FLOP (6*N*T) e i
tempi stimati su hardware tipico. Cosi' decidi PRIMA di spendere.

I LIMITI ONESTI
---------------
- Tokenizer a CARATTERE: semplice e universale, ma sequenze lunghe e niente
  struttura di sottoparole (l'esercizio 3 ti fa montare il BPE della
  lezione 1.5: e' il naturale upgrade).
- Un preset 10M su TinyStories non e' ChatGPT: e' un modello che scrive
  storielle. Per la scala vera (0.5B+) la ricetta industriale e' nanochat
  di Karpathy; questo file ti fa capire OGNI riga di quella ricetta.
==============================================================================
"""
import sys, os, math, argparse, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    print("Questa lezione richiede PyTorch:  pip install torch"); sys.exit(0)


# --------------------------- i preset (il "dial") ---------------------------
PRESET = {  # nome: (D, strati, teste, contesto)
    "smoke": (64, 2, 2, 32),      # per il test sul corpus giocattolo
    "1M":    (128, 4, 4, 128),
    "10M":   (256, 8, 8, 256),
    "50M":   (512, 10, 8, 512),
}

def piano_di_volo(n_param):
    """Le formule della lezione 4.1: cosa costera' addestrare questo modello."""
    T = 20 * n_param                    # Chinchilla: ~20 token per parametro
    C = 6 * n_param * T                 # FLOP totali di pre-training
    print(f"  parametri: {n_param/1e6:.1f}M | token ottimali: ~{T/1e9:.2f}B"
          f" | calcolo: {C:.1e} FLOP")
    for nome, flops in [("GPU consumer (~20 TFLOP eff.)", 20e12),
                        ("1x H100     (~400 TFLOP eff.)", 400e12)]:
        print(f"    su {nome}: ~{C/flops/3600:.1f} ore")


# ------------------------- il GPT (lezione 1.4, adulta) ----------------------
class Blocco(nn.Module):
    def __init__(self, D, teste, ctx):
        super().__init__()
        self.ln1 = nn.LayerNorm(D)
        self.attn = nn.MultiheadAttention(D, teste, batch_first=True)
        self.ln2 = nn.LayerNorm(D)
        self.mlp = nn.Sequential(nn.Linear(D, 4*D), nn.GELU(), nn.Linear(4*D, D))
        self.register_buffer("maschera", torch.triu(torch.ones(ctx, ctx), 1).bool())

    def forward(self, x):
        L = x.shape[1]
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x),
                         attn_mask=self.maschera[:L, :L], need_weights=False)
        x = x + a                        # residuo (lezione 1.4)
        return x + self.mlp(self.ln2(x))

class MiniGPT(nn.Module):
    def __init__(self, V, D, strati, teste, ctx):
        super().__init__()
        self.ctx = ctx
        self.emb_tok = nn.Embedding(V, D)
        self.emb_pos = nn.Embedding(ctx, D)
        self.blocchi = nn.ModuleList(Blocco(D, teste, ctx) for _ in range(strati))
        self.ln = nn.LayerNorm(D)
        self.testa = nn.Linear(D, V, bias=False)
        self.testa.weight = self.emb_tok.weight     # pesi legati (come i GPT veri)

    def forward(self, idx):
        pos = torch.arange(idx.shape[1], device=idx.device)
        x = self.emb_tok(idx) + self.emb_pos(pos)
        for b in self.blocchi:
            x = b(x)
        return self.testa(self.ln(x))

    @torch.no_grad()
    def genera(self, idx, n, T=0.8):
        for _ in range(n):
            logits = self(idx[:, -self.ctx:])[:, -1, :] / T   # lezione 1.6!
            idx = torch.cat([idx, torch.multinomial(F.softmax(logits, -1), 1)], 1)
        return idx


# ------------------------------- il training --------------------------------
def addestra(testo, preset, passi, device, out="checkpoints/modello.pt"):
    D, strati, teste, ctx = PRESET[preset]
    # tokenizer a carattere: universale (esercizio 3: sostituisci col BPE)
    chars = sorted(set(testo))
    c2i = {c: i for i, c in enumerate(chars)}
    dati = torch.tensor([c2i[c] for c in testo], dtype=torch.long)

    m = MiniGPT(len(chars), D, strati, teste, ctx).to(device)
    n_param = sum(p.numel() for p in m.parameters())
    print(f"\npreset {preset} | vocabolario: {len(chars)} caratteri | device: {device}")
    piano_di_volo(n_param)
    print(f"  (questo run: {passi} passi -- per l'addestramento COMPLETO vedi sopra)\n")

    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    B = 32
    t0 = time.time()
    for passo in range(passi):
        ix = torch.randint(len(dati) - ctx - 1, (B,))
        xb = torch.stack([dati[i:i+ctx] for i in ix]).to(device)
        yb = torch.stack([dati[i+1:i+ctx+1] for i in ix]).to(device)
        loss = F.cross_entropy(m(xb).view(-1, len(chars)), yb.view(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if passo % max(1, passi // 5) == 0:
            print(f"  passo {passo:5d}  loss {loss.item():.3f}"
                  f"  ({(time.time()-t0):.0f}s)")

    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({"modello": m.state_dict(), "chars": chars,
                "preset": preset}, out)
    print(f"\ncheckpoint salvato: {out}")

    # assaggio di generazione (temperatura 0.8, lezione 1.6)
    seme = torch.tensor([[c2i[testo[0]]]], device=device)
    uscita = m.genera(seme, 250)
    print("\n--- GENERAZIONE (250 caratteri dal modello appena nato) ---")
    print("".join(chars[i] for i in uscita[0].tolist()))
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", help="file di testo su cui addestrare (modalita' vera)")
    ap.add_argument("--preset", default=None, choices=list(PRESET))
    ap.add_argument("--passi", type=int, default=None)
    ap.add_argument("--genera", help="genera da un checkpoint salvato")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.genera:                                  # solo generazione
        ck = torch.load(args.genera, map_location=device)
        D, strati, teste, ctx = PRESET[ck["preset"]]
        m = MiniGPT(len(ck["chars"]), D, strati, teste, ctx).to(device)
        m.load_state_dict(ck["modello"])
        c2i = {c: i for i, c in enumerate(ck["chars"])}
        seme = torch.tensor([[0]], device=device)
        print("".join(ck["chars"][i] for i in m.genera(seme, 500)[0].tolist()))
        sys.exit(0)

    if args.corpus:                                  # MODALITA' VERA
        testo = open(args.corpus, encoding="utf-8").read()
        print(f"corpus: {args.corpus} ({len(testo)/1e6:.1f}M caratteri)")
        addestra(testo, args.preset or "10M", args.passi or 20000, device)
    else:                                            # SMOKE TEST (CI)
        print("--- SMOKE TEST sul corpus giocattolo (nessun --corpus dato) ---")
        from comune import FRASI
        testo = ". ".join(FRASI * 60) + "."
        addestra(testo, "smoke", args.passi or 300, device)
        print("\nTutto l'ingranaggio funziona. Ora sul TUO PC:")
        print("  python3 lezione6_2_il_tuo_llm.py --corpus tuo_testo.txt --preset 10M")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# 1. (base) Smoke test con --passi 2000: la generazione diventa quasi-corpus?
#    E' overfitting: su un corpus microscopico e' inevitabile (lezione 1.1).
# 2. (medio) Scarica TinyStories (o un libro da Gutenberg/LiberLiber), lancia
#    --preset 1M per ~10000 passi su GPU (o pazienza su CPU) e osserva la
#    nascita di parole vere, poi di frasi. Annota A CHE PASSO emergono.
# 3. (sfida) Sostituisci il tokenizer a carattere con il BPE della lezione 1.5
#    (addestralo sul corpus, poi tokenizza). A parita' di passi la loss per
#    CARATTERE migliora? Le sequenze si accorciano? E' l'upgrade che fanno
#    tutti i modelli veri.
# ==============================================================================
