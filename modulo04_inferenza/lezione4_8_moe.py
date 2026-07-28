"""
==============================================================================
 LEZIONE 4.8 — MIXTURE OF EXPERTS: come fai girare un 284B su un portatile
==============================================================================

LA DOMANDA CHE NASCE DALLA REALTA'
----------------------------------
Nel 2026 Salvatore Sanfilippo (antirez) pubblica DS4, un motore di inferenza
che fa girare DeepSeek V4 Flash — 284 MILIARDI di parametri — su un Mac con
96-128 GB di RAM. Ma la lezione 4.1 ha calcolato che un 200B non ci sta.
Dov'e' l'inganno?

Non c'e' inganno: quel modello e' un MIXTURE OF EXPERTS (MoE), e il conto
della 4.1 vale per i modelli DENSI. Questa lezione spiega la differenza,
perche' e' l'architettura di tutti i modelli di frontiera di oggi.

L'IDEA
------
In un modello denso OGNI parametro partecipa a OGNI token. In un MoE la
grande matrice finale viene sostituita da N ESPERTI (N matrici) piu' un
ROUTER (una piccola rete che decide, token per token, quali esperti usare):

    denso:  logits = ctx @ W
    MoE:    gate   = softmax(ctx @ Wr)         <- il router: chi lavora?
            logits = somma dei k esperti scelti, pesati dal gate

Con N=64 esperti e k=2 attivi, per ogni token lavora ~1/32 della rete.

IL DISACCOPPIAMENTO (il punto della lezione)
--------------------------------------------
    il CALCOLO  scala con i parametri ATTIVI   (pochi)
    la MEMORIA  scala con i parametri TOTALI   (tutti!)
Gli esperti non usati non fanno calcoli, ma devono comunque STARE da qualche
parte: non sai in anticipo quali serviranno al prossimo token. Ecco perche'
DS4 chiede lo stesso 96-128 GB di RAM: il MoE regala calcolo, NON memoria.

Ed ecco perche' DS4 quantizza in modo AGGRESSIVO proprio gli esperti (a ~2
bit) lasciando router e parti condivise in precisione piena: gli esperti sono
la massa dei parametri, quindi e' li' che si guadagna. Quel trade-off e' la
lezione 4.9.

COSA FA QUESTO FILE
-------------------
Sostituisce la testa finale del nostro modello con un MoE (router + 4 esperti)
e misura:
 A) il conto dei parametri: totali vs attivi, e cosa implica per RAM e calcolo;
 B) qualita' vs numero di esperti attivi (top-k), il vero pomello dei MoE;
 C) la SPECIALIZZAZIONE degli esperti — con una sorpresa;
 D) il bilanciamento del carico e gli "esperti morti", il problema classico.

NOTA DI METODO: l'attention del modello base resta CONGELATA; addestriamo solo
la testa (densa o MoE). Cosi' l'unica variabile dell'esperimento e' il MoE.
Addestriamo con gating "soft" (tutti gli esperti) e valutiamo a top-k, che e'
esattamente il regime di un motore di INFERENZA come DS4.
==============================================================================
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from comune import Vocabolario, costruisci_esempi, softmax
from corpus_ricco import FRASI_RICCHE
from modello import ModelloAttention

# le famiglie semantiche gia' presenti nel corpus (vedi corpus_ricco.py)
FAMIGLIE = {
    "regno":    FRASI_RICCHE[0:10],
    "mestieri": FRASI_RICCHE[10:16],
    "capitali": FRASI_RICCHE[16:20],
    "creature": FRASI_RICCHE[20:24],
    "colori":   FRASI_RICCHE[24:28],
}


# --- la testa MoE: un router + N esperti ------------------------------------
class TestaMoE:
    """Sostituisce la singola matrice W (D,V) con:
         Wr (D,N)     il router: da una rappresentazione ai punteggi sugli esperti
         WE (N,D,V)   gli esperti: N matrici di uscita
    Il gate softmax dice QUANTO pesa ogni esperto per ogni token."""

    def __init__(self, D, V, n_esperti, seed=0):
        rng = np.random.default_rng(seed)
        self.D, self.V, self.N = D, V, n_esperti
        self.Wr = rng.standard_normal((D, n_esperti)) * 0.1
        self.WE = rng.standard_normal((n_esperti, D, V)) * 0.1

    def forward(self, ctx, k=None):
        """k=None -> gating soft (tutti gli esperti, usato in addestramento).
        k=intero  -> si tengono solo i k esperti col gate piu' alto e si
        ri-normalizza: e' cio' che fa un motore di inferenza vero."""
        gate = softmax(ctx @ self.Wr)                    # (Nx, N)
        if k is not None and k < self.N:
            soglia = np.sort(gate, axis=1)[:, -k][:, None]
            gate = np.where(gate >= soglia, gate, 0.0)
            gate = gate / gate.sum(axis=1, keepdims=True)
        h = np.einsum('nd,edv->nev', ctx, self.WE)       # uscita di ogni esperto
        logits = np.einsum('ne,nev->nv', gate, h)        # combinazione pesata
        return softmax(logits), gate, h

    def train(self, ctx, Y, passi=4000, lr=0.5):
        """Backward a mano: e' la solita cross-entropy, piu' il gradiente che
        passa DAL router (softmax, come in lezione 1.1)."""
        N = len(ctx)
        for _ in range(passi + 1):
            probs, gate, h = self.forward(ctx)           # soft: tutti attivi
            dlogits = probs.copy(); dlogits[np.arange(N), Y] -= 1; dlogits /= N
            # gradiente sugli esperti: pesato dal gate
            dWE = np.einsum('ne,nd,nv->edv', gate, ctx, dlogits)
            # gradiente sul router: quanto l'uscita di ogni esperto ha aiutato
            dgate = np.einsum('nv,nev->ne', dlogits, h)
            ds = gate * (dgate - (dgate * gate).sum(axis=1, keepdims=True))
            dWr = ctx.T @ ds
            self.WE -= lr * dWE
            self.Wr -= lr * dWr

    # --- contabilita' dei parametri (il cuore della lezione) ---------------
    def parametri_totali(self):
        return self.Wr.size + self.WE.size

    def parametri_attivi(self, k):
        """Solo il router + i k esperti effettivamente calcolati."""
        return self.Wr.size + k * self.D * self.V


def train_denso(ctx, Y, D, V, passi=4000, lr=0.5, seed=0):
    """La testa densa di riferimento: una sola matrice W."""
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((D, V)) * 0.1
    N = len(ctx)
    for _ in range(passi + 1):
        probs = softmax(ctx @ W)
        dlogits = probs.copy(); dlogits[np.arange(N), Y] -= 1; dlogits /= N
        W -= lr * (ctx.T @ dlogits)
    return W


def perdita(probs, Y):
    loss = -np.log(probs[np.arange(len(Y)), Y] + 1e-9).mean()
    return float(loss), float(np.exp(loss))


if __name__ == "__main__":
    C, D, NESP = 4, 32, 4
    vocab = Vocabolario(FRASI_RICCHE)
    V = vocab.V
    X, Y = costruisci_esempi(FRASI_RICCHE, vocab, C)

    print("--- addestro il modello base; poi l'attention resta CONGELATA ---")
    base = ModelloAttention(vocab, C=C, D=D, seed=1)
    base.train(X, Y, passi=6000, verbose=False)
    CTX, _ = base.contesto(X)          # le rappresentazioni, calcolate una volta

    # teste a confronto, addestrate sulle STESSE rappresentazioni
    W_denso = train_denso(CTX, Y, D, V)
    moe = TestaMoE(D, V, NESP, seed=0)
    moe.train(CTX, Y)

    # === A. IL CONTO DEI PARAMETRI =========================================
    print("\n=== A. PARAMETRI: totali vs attivi ===")
    p_denso = D * V
    print(f"  testa densa            : {p_denso:6d} parametri (tutti attivi)")
    print(f"  testa MoE ({NESP} esperti) : {moe.parametri_totali():6d} parametri totali")
    print(f"{'k attivi':>10} | {'param. attivi':>13} | {'% del totale':>12}")
    print("-" * 42)
    for k in range(1, NESP + 1):
        pa = moe.parametri_attivi(k)
        print(f"{k:>10} | {pa:>13} | {100*pa/moe.parametri_totali():>11.0f}%")
    print("  Lettura: il CALCOLO segue questa colonna (pochi parametri attivi),")
    print("  ma la MEMORIA deve contenerli TUTTI: non sai in anticipo quali")
    print("  esperti servira' il prossimo token. Il MoE regala calcolo, non RAM.")

    # === B. QUALITA' vs ESPERTI ATTIVI =====================================
    print("\n=== B. QUALITA' vs NUMERO DI ESPERTI ATTIVI (top-k) ===")
    probs_d = softmax(CTX @ W_denso)
    loss_d, ppl_d = perdita(probs_d, Y)
    print(f"{'testa':>22} | {'param.attivi':>12} | {'loss':>6} | {'PPL':>6}")
    print("-" * 56)
    print(f"{'densa (riferimento)':>22} | {p_denso:>12} | {loss_d:>6.3f} | {ppl_d:>6.2f}")
    for k in range(1, NESP + 1):
        pk, _, _ = moe.forward(CTX, k=k)
        lk, ppk = perdita(pk, Y)
        etichetta = f"MoE top-{k}" + (" (=soft)" if k == NESP else "")
        print(f"{etichetta:>22} | {moe.parametri_attivi(k):>12} | {lk:>6.3f} | {ppk:>6.2f}")
    print("  Lettura (leggere i numeri, non le attese): NON c'e' un degrado")
    print("  graduale. top-2, top-3 e top-4 danno la STESSA loss: da 2 esperti")
    print("  in su non cambia nulla, e solo top-1 perde qualcosa. Il motivo lo")
    print("  scopriamo nella parte C: il gate concentra quasi tutta la massa su")
    print("  2 soli esperti, quindi il terzo e il quarto non aggiungono nulla.")
    print("  Nota onesta: qui il MoE NON batte la testa densa — la pareggia")
    print("  usando piu' parametri attivi. Il vantaggio vero nasce quando k/N e'")
    print("  piccolo (2 esperti su 64 = 1/32 del lavoro), non 2 su 4.")

    # === C. SPECIALIZZAZIONE ===============================================
    print("\n=== C. GLI ESPERTI SI SPECIALIZZANO? (gate medio per famiglia) ===")
    print(f"{'famiglia':>10} | " + " | ".join(f"esp{e}" for e in range(NESP)) + " | dominante")
    print("-" * 52)
    dominanti = {}
    for nome, frasi in FAMIGLIE.items():
        Xf, _ = costruisci_esempi(frasi, vocab, C)
        ctxf, _ = base.contesto(Xf)
        _, gf, _ = moe.forward(ctxf)
        med = gf.mean(axis=0)
        dominanti[nome] = int(np.argmax(med))
        print(f"{nome:>10} | " + " | ".join(f"{v:.2f}" for v in med) +
              f" |  esp{dominanti[nome]}")
    print(f"\n  esperti distinti usati come dominanti: "
          f"{len(set(dominanti.values()))}/{NESP}")

    # LA SORPRESA: il criterio non e' il TEMA ma la STRUTTURA sintattica.
    # 'capitali' e 'colori' sono le uniche famiglie a costruzione copulare
    # ("roma E la capitale", "il cielo E di colore"); le altre hanno un verbo
    # d'azione. Verifichiamolo invece di raccontarlo.
    print("\n  Ipotesi: il router divide per STRUTTURA, non per tema.")
    id_e = vocab.tok2id.get("e")
    _, gate_tutti, _ = moe.forward(CTX)
    con_e  = np.array([gate_tutti[i] for i, r in enumerate(X) if id_e in r])
    senza_e = np.array([gate_tutti[i] for i, r in enumerate(X) if id_e not in r])
    print(f"  contesti CON 'e' copulare ({len(con_e):3d}): " +
          " ".join(f"{v:.2f}" for v in con_e.mean(axis=0)))
    print(f"  contesti SENZA 'e'        ({len(senza_e):3d}): " +
          " ".join(f"{v:.2f}" for v in senza_e.mean(axis=0)))
    scarto = float(np.abs(con_e.mean(axis=0) - senza_e.mean(axis=0)).max())
    print(f"  massimo scarto sul gate: {scarto:.2f}")

    # === D. BILANCIAMENTO DEL CARICO =======================================
    print("\n=== D. BILANCIAMENTO DEL CARICO (il problema classico dei MoE) ===")
    carico = gate_tutti.mean(axis=0)
    print("  carico medio per esperto: " + " ".join(f"{v:.2f}" for v in carico))
    print(f"  ideale (uniforme)       : " + " ".join(f"{1/NESP:.2f}" for _ in range(NESP)))
    print(f"  esperti 'morti' (carico < 0.05): {int((carico < 0.05).sum())}")
    print(f"  squilibrio (max/min): {carico.max()/max(carico.min(), 1e-9):.1f}x")

    # === LETTURA ===========================================================
    print("\n--- LA LEZIONE ---")
    print(" 1) MoE = calcolo sparso, memoria densa. E' il motivo per cui un 284B")
    print("    gira su un portatile MA pretende comunque ~100 GB di RAM.")
    print(" 2) Il numero di esperti attivi (k) e' il pomello qualita'/costo, ma")
    print("    qui satura subito (top-2 = top-4): non serve attivarne di piu' di")
    print("    quanti il router ne usi davvero. Su questa scala il MoE pareggia")
    print("    la testa densa senza batterla: il guadagno sta nel rapporto k/N,")
    print("    che diventa interessante con decine di esperti, non con quattro.")
    print(" 3) Gli esperti SI specializzano, ma non come ci aspetteremmo: qui il")
    print("    router separa per STRUTTURA SINTATTICA (copula vs verbo d'azione),")
    print("    non per argomento. Nei MoE veri vale lo stesso: le partizioni")
    print("    seguono pattern di token, non categorie leggibili da un umano.")
    print("    Attenzione: qui gli esperti sono 4 e il corpus e' minuscolo — e'")
    print("    un'ipotesi coerente con la letteratura, non una dimostrazione.")
    print(" 4) Il carico non si distribuisce da solo: nei MoE veri si aggiunge")
    print("    una loss ausiliaria di bilanciamento per non sprecare capacita'.")
    print("\n Prossimo passo (lezione 4.9): gli esperti sono la MASSA dei")
    print(" parametri, quindi e' li' che conviene quantizzare — ed e' esattamente")
    print(" cio' che fa DS4, lasciando il router in precisione piena.")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# Prova a risolverli modificando questo file (o una copia). Le soluzioni non
# sono fornite: l'obiettivo e' sperimentare e osservare i numeri.
#
# 1. (base) Porta gli esperti a 8 e poi a 16 (a parita' di corpus): quanti
#    restano davvero usati? Compare il numero di esperti 'morti': e' il motivo
#    per cui non si scala il numero di esperti a piacere.
# 2. (medio) Implementa la loss ausiliaria di bilanciamento: aggiungi al
#    gradiente un termine che penalizza il carico sbilanciato (es. spinge il
#    carico medio di ogni esperto verso 1/N). Il carico si pareggia? La loss
#    principale peggiora? E' il trade-off reale dei MoE.
# 3. (sfida) Rifai il conto della lezione 4.1 per un MoE: dato un modello con
#    T parametri totali, N esperti e k attivi, scrivi le due formule separate
#    per la RAM necessaria e per i FLOP per token. Applicale a DeepSeek V4
#    Flash (284B) e verifica se torna il requisito di ~100 GB dichiarato da
#    DS4 con gli esperti a 2 bit (lezione 4.2 per i byte/peso).
# ==============================================================================
