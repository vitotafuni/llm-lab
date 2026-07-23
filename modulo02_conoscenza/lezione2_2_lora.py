"""
==============================================================================
 LEZIONE 2.2 — LoRA / ADAPTER (aggiungere parametri invece di modificarli)
==============================================================================

L'IDEA
------
In lezione 2.1 modificavamo W e rischiavamo di rovinare fatti vicini. Strategia opposta:
NON tocchiamo i pesi originali (li "congeliamo") e aggiungiamo accanto una
piccola correzione addestrabile. Solo la correzione impara i fatti nuovi.
Gli originali restano identici -> i fatti vecchi non possono essere dimenticati
dal training (catastrophic forgetting evitato: l'origine e' immutata).

LoRA = Low-Rank Adaptation
--------------------------
La correzione non e' una matrice piena D x V (sarebbe grande come W). La
fattorizziamo in rango basso r:

        ΔW = B · A        con A (D x r),  B (r x V),  r piccolo (qui r=2)

Cosi' i parametri NUOVI sono pochissimi: D*r + r*V invece di D*V.
L'output diventa:   logits = (W + B·A)ᵀ ... cioe' contesto @ (W + A.T? )
(qui implementiamo: logits = ctx @ W  +  ctx @ A @ B, con A: D x r, B: r x V)

Addestriamo SOLO A e B sui dati nuovi. W, Wq, Wk, Wv, E restano fermi.

VANTAGGI (perche' e' lo standard moderno del fine-tuning)
---------------------------------------------------------
- pochi parametri da addestrare -> veloce ed economico.
- W originale intatto -> puoi STACCARE l'adapter e tornare al modello base,
  o tenere piu' adapter (uno per dominio) e attivarli a piacere.
- niente oblio dei fatti vecchi causato dall'update, perche' i pesi che li
  contengono non vengono toccati.

ESEMPIO
-------
Insegniamo un fatto NUOVO che il corpus non contiene:
   "il re comanda l esercito"
cioe' dopo il contesto "... re comanda l" vogliamo "esercito".
Aggiungiamo i token nuovi (comanda, esercito) e addestriamo solo l'adapter.

DA OSSERVARE
------------
- prima: il modello non sa completare la frase nuova.
- dopo aver addestrato solo A,B: la completa.
- i fatti vecchi (es. "il principe diventera" -> "re") restano corretti,
  perche' W non e' stato toccato.
==============================================================================
"""
import numpy as np
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from comune import FRASI, Vocabolario, costruisci_esempi, softmax
from modello import ModelloAttention


def estendi_vocab_e_modello(m, vocab, nuovi_token):
    for t in nuovi_token:
        if t not in vocab.tok2id:
            vocab.lista.append(t)
            vocab.tok2id[t] = len(vocab.lista) - 1
            vocab.id2tok[len(vocab.lista) - 1] = t
            vocab.V += 1
    nuovi = vocab.V - m.E.shape[0]
    if nuovi > 0:
        m.E = np.vstack([m.E, np.random.randn(nuovi, m.D) * 0.1])
        m.W = np.hstack([m.W, np.random.randn(m.D, nuovi) * 0.1])
        m.V = vocab.V


class AdapterLoRA:
    """Correzione a rango r applicata alla proiezione finale.
       logits = ctx @ (W + A @ B). Solo A, B sono addestrabili."""
    def __init__(self, D, V, r=2, seed=0):
        rng = np.random.default_rng(seed)
        self.A = rng.standard_normal((D, r)) * 0.05   # D x r
        self.B = np.zeros((r, V))                      # r x V (parte da 0:
        #                                                all'inizio non cambia nulla)

    def logits(self, ctx, W):
        return ctx @ W + ctx @ self.A @ self.B

    def train(self, m, X, Y, passi=3000, lr=0.3, verbose=False):
        N = len(X)
        for p in range(passi + 1):
            ctx, _ = m.contesto(X)               # W,Wq,Wk,Wv,E CONGELATI
            logits = self.logits(ctx, m.W)
            probs = softmax(logits)
            loss = -np.log(probs[np.arange(N), Y] + 1e-9).mean()

            dl = probs.copy(); dl[np.arange(N), Y] -= 1; dl /= N   # (N,V)
            # logits = ctx@W + (ctx@A)@B ; aggiorniamo solo A,B
            cA = ctx @ self.A                    # (N, r)
            dB = cA.T @ dl                       # (r, V)
            dA = ctx.T @ (dl @ self.B.T)         # (D, r)
            self.A -= lr * dA
            self.B -= lr * dB
            if verbose and p % 600 == 0:
                print(f"passo {p:4d}   loss(adapter) = {loss:.4f}")

    def predici(self, m, vocab, parole, k=3):
        ids = m._ctx_ids(parole)
        ctx, _ = m.contesto(np.array([ids]))
        probs = softmax(self.logits(ctx, m.W))[0]
        top = np.argsort(probs)[::-1][:k]
        return [(vocab.id2tok[j], round(float(probs[j]), 2)) for j in top]


if __name__ == "__main__":
    vocab = Vocabolario(FRASI)
    C = 4
    m = ModelloAttention(vocab, C=C, D=16)
    X, Y = costruisci_esempi(FRASI, vocab, C)
    print("--- TRAINING DEL MODELLO BASE ---")
    m.train(X, Y, verbose=True)

    # nuovo fatto da insegnare, con parole mai viste
    FRASI_NUOVE = ["il re comanda l esercito"]
    estendi_vocab_e_modello(m, vocab, ["comanda", "esercito"])
    Xn, Yn = costruisci_esempi(FRASI_NUOVE, vocab, C)

    adapter = AdapterLoRA(m.D, vocab.V, r=2)

    print("\n--- PRIMA (adapter a zero = modello base) ---")
    print("dopo 'il re comanda l':", adapter.predici(m, vocab, ["il","re","comanda","l"]))
    print("dopo 'il principe diventera':", adapter.predici(m, vocab, ["il","principe","diventera"]))

    print("\n--- ADDESTRO SOLO L'ADAPTER (W congelato) ---")
    # ATTENZIONE: addestrare SOLO sui dati nuovi fa ricomparire il forgetting,
    # non perche' tocchiamo W, ma perche' l'adapter impara a dominare ogni
    # contesto. Rimedio standard = REHEARSAL: mescoliamo qualche esempio
    # vecchio agli esempi nuovi, cosi' l'adapter impara il fatto nuovo SENZA
    # calpestare i vecchi.
    Xmix = np.vstack([Xn, X])          # nuovi + tutti i vecchi
    Ymix = np.concatenate([Yn, Y])
    adapter.train(m, Xmix, Ymix, verbose=True)

    print("\n--- DOPO ---")
    print("dopo 'il re comanda l':", adapter.predici(m, vocab, ["il","re","comanda","l"]))
    print("\n--- I FATTI VECCHI sopravvivono? (W non toccato) ---")
    print("dopo 'il principe diventera':", adapter.predici(m, vocab, ["il","principe","diventera"]))
    print("dopo 'l uomo lavora nel':", adapter.predici(m, vocab, ["l","uomo","lavora","nel"]))
    print("dopo 'la':", adapter.predici(m, vocab, ["la"]))
    print(f"\nParametri adapter: {adapter.A.size + adapter.B.size} "
          f"(vs W intero = {m.W.size}). Pochi pesi, fatto nuovo appreso,")
    print("fatti vecchi intatti perche' l'originale e' rimasto congelato.")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# Prova a risolverli modificando questo file (o una copia). Le soluzioni non
# sono fornite: l'obiettivo e' sperimentare e osservare i numeri.
#
# 1. (base) Prova r=1 e r=8: quanti parametri ha l'adapter e come cambia
#    la capacita' di imparare il fatto nuovo?
# 2. (medio) Togli il rehearsal (addestra solo sul fatto nuovo) e osserva il
#    forgetting che ritorna. Poi trova il MINIMO numero di esempi vecchi da
#    mescolare perche' i fatti vecchi sopravvivano.
# 3. (sfida) Addestra DUE adapter separati per due fatti diversi e prova ad
#    attivarli insieme (somma dei due BA). Interferiscono?
#
# ==============================================================================
