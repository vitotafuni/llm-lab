"""
==============================================================================
 LEZIONE 1.2 — IL CONTESTO (finestra di piu' token)
==============================================================================

PROBLEMA DI lezione 1.1: il bigram guarda UN solo token. Ma "governa" puo' seguire sia
"re" sia "regina". La lingua ha bisogno di memoria.

IDEA: per predire il successivo guardiamo gli ultimi C token. Per trasformare
C embedding in UNA rappresentazione, qui facciamo la MEDIA:
      h = media(E[t1], E[t2], ... E[tC]) ; probs = softmax(h @ W)

Il dato di addestramento diventa (C token -> 1 token), con finestra mobile.

LIMITE (che motiva lezione 1.3): la media tratta tutte le parole uguali. Ma il soggetto
conta piu' dell'articolo. In lezione 1.3 l'ATTENTION imparera' DA SOLA quanto pesarle.

DA OSSERVARE: la loss scende piu' in basso di lezione 1.1; la generazione e' piu' coerente.
==============================================================================
"""
import numpy as np
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from comune import FRASI, Vocabolario, softmax, costruisci_esempi

np.random.seed(0)
vocab = Vocabolario(FRASI)
V, C, D = vocab.V, 3, 16
X, Y = costruisci_esempi(FRASI, vocab, C)

E = np.random.randn(V, D) * 0.1
W = np.random.randn(D, V) * 0.1

def forward(Xb):
    emb = E[Xb]; h = emb.mean(axis=1); return h, softmax(h @ W)

def train(passi=3000, lr=0.5):
    global E, W
    N = len(X)
    for p in range(passi + 1):
        h, probs = forward(X)
        loss = -np.log(probs[np.arange(N), Y] + 1e-9).mean()
        dl = probs.copy(); dl[np.arange(N), Y] -= 1; dl /= N
        dh = dl @ W.T
        W -= lr * (h.T @ dl)
        np.add.at(E, X, -lr * np.repeat(dh[:, None, :], C, axis=1) / C)
        if p % 600 == 0: print(f"passo {p:4d}   loss = {loss:.4f}")

def predici(parole, k=3):
    ids = vocab.codifica(parole)[-C:]
    ids = [vocab.pad_id]*(C-len(ids)) + ids
    _, probs = forward(np.array([ids]))
    top = np.argsort(probs[0])[::-1][:k]
    return [(vocab.id2tok[j], round(float(probs[0][j]), 2)) for j in top]

def genera(inizio, n=6):
    seq = inizio.split()
    for _ in range(n): seq.append(predici(seq, 1)[0][0])
    return " ".join(seq)

if __name__ == "__main__":
    print(f"Vocab {V} | C={C} | parametri {E.size+W.size}\n--- TRAINING ---")
    train()
    print("\n--- PREDIZIONI ---")
    print("dopo 'il principe diventera':", predici(['il','principe','diventera']))
    print("\n--- GENERAZIONE ---")
    print(genera("il re")); print(genera("la principessa"))


# ==============================================================================
# ESERCIZI
# ==============================================================================
# Prova a risolverli modificando questo file (o una copia). Le soluzioni non
# sono fornite: l'obiettivo e' sperimentare e osservare i numeri.
#
# 1. (base) Porta C da 3 a 1: la loss torna quella del bigram (lezione 1.1)?
#    Spiega perche' C=1 con media equivale (quasi) al bigram.
# 2. (medio) Aggiungi una frase ambigua che SOLO un contesto lungo puo'
#    risolvere e trova il C minimo che la risolve.
# 3. (sfida) Sostituisci la media con una media PESATA a pesi fissi
#    (es. piu' peso alle parole recenti). Migliora? E' un primo passo
#    verso l'attention della lezione 1.3.
#
# ==============================================================================
