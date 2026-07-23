"""
==============================================================================
 LEZIONE 1.1 — IL MODELLO BASE (next-token prediction, "bigram")
==============================================================================

CONCETTO
--------
Un modello linguistico assegna a ogni possibile token successivo una
probabilita'. Lo si addestra mostrandogli esempi reali e correggendo i pesi
finche' sbaglia poco. Quattro ingredienti (uguali nei modelli da miliardi):

1) TOKENIZZAZIONE : testo -> token -> numeri (indici nel vocabolario).
2) EMBEDDING (E)  : ogni token = un vettore di D numeri. All'inizio casuali;
                    dopo il training diventano la "rappresentazione" del token.
                    E' il tuo "4096 pesi per token" (qui D piccolo).
3) PESI (W)       : trasformano l'embedding in punteggi sul token successivo.
4) TRAINING       : forward -> loss (cross-entropy) -> gradiente -> update,
                    ripetuto. La loss che scende = il modello impara.

"bigram" = guarda SOLO il token precedente (nessun contesto). Lo togliamo in lezione 1.2.

DA OSSERVARE: loss che scende; predizioni sensate; CONCETTI EMERGENTI
(re~regina, uomo~donna, re-uomo+donna~regina) mai programmati.
==============================================================================
"""
import numpy as np
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from comune import FRASI, Vocabolario, softmax, embedding_simili, analogia

np.random.seed(0)
vocab = Vocabolario(FRASI, con_pad=False)
V = vocab.V

# coppie bigram (contesto di 1 token)
X, Y = [], []
for f in FRASI:
    ids = vocab.codifica(f.split())
    for a, b in zip(ids[:-1], ids[1:]):
        X.append(a); Y.append(b)
X, Y = np.array(X), np.array(Y)

D = 8
E = np.random.randn(V, D) * 0.1
W = np.random.randn(D, V) * 0.1

def forward(ids):
    h = E[ids]; return h, softmax(h @ W)

def train(passi=2000, lr=0.5):
    global E, W
    N = len(X)
    for p in range(passi + 1):
        h, probs = forward(X)
        loss = -np.log(probs[np.arange(N), Y] + 1e-9).mean()
        dl = probs.copy(); dl[np.arange(N), Y] -= 1; dl /= N
        W -= lr * (h.T @ dl)
        np.add.at(E, X, -lr * (dl @ W.T))
        if p % 400 == 0: print(f"passo {p:4d}   loss = {loss:.4f}")

def predici(parola, k=3):
    _, probs = forward(np.array([vocab.tok2id[parola]]))
    top = np.argsort(probs[0])[::-1][:k]
    return [(vocab.id2tok[j], round(float(probs[0][j]), 2)) for j in top]

if __name__ == "__main__":
    print(f"Vocab {V} | parametri {E.size + W.size}\n--- TRAINING ---")
    train()
    print("\n--- PREDIZIONI ---")
    for p in ["il", "la", "re"]: print(f"dopo '{p}': {predici(p)}")
    print("\n--- CONCETTI EMERGENTI ---")
    print("re ~", embedding_simili(E, vocab, "re"))
    print("re - uomo + donna ->", analogia(E, vocab, "re", "uomo", "donna"))


# ==============================================================================
# ESERCIZI
# ==============================================================================
# Prova a risolverli modificando questo file (o una copia). Le soluzioni non
# sono fornite: l'obiettivo e' sperimentare e osservare i numeri.
#
# 1. (base) Aggiungi 3 frasi nuove al corpus con una parola mai vista (es.
#    'cavaliere') e riaddestra. Verifica con simili() a chi assomiglia.
# 2. (medio) Dimezza D (da 8 a 4) e raddoppialo (a 16): come cambia la loss
#    finale? Perche' un embedding piu' grande non sempre aiuta su un corpus
#    cosi' piccolo? (suggerimento: overfitting vs capacita')
# 3. (sfida) L'analogia re-uomo+donna funziona. Costruisci un corpus in cui
#    emerga un'altra dimensione (es. singolare/plurale) e verificala con
#    analogia(). Cosa serve nel corpus perche' la dimensione emerga?
#
# ==============================================================================
