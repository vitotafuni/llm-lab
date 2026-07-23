"""
==============================================================================
 LEZIONE 1.3 — L'ATTENTION (il cuore dei Transformer)
==============================================================================

PROBLEMA DI lezione 1.2: la media pesa tutte le parole uguali. Servono pesi DIVERSI,
e quali contano dipende dalla situazione.

IDEA: il modello calcola per ogni parola del contesto un punteggio di
rilevanza e fa una MEDIA PESATA. I pesi non sono fissi: li produce il modello.

QUERY / KEY / VALUE (da tre matrici Wq, Wk, Wv):
  q = ultima parola @ Wq   "cosa cerco"
  k = ogni parola  @ Wk    "cosa offro"
  v = ogni parola  @ Wv    "informazione che porto"
  attn = softmax(q.k / sqrt(D))      pesi che sommano a 1
  ctx  = somma_i attn_i * v_i        media pesata
  probs = softmax(ctx @ W)

Impilando piu' strati come questo (multi-head) si ottiene un Transformer:
la stessa famiglia di GPT/Claude.

DA OSSERVARE: stampiamo i PESI DI ATTENTION; il modello mette piu' peso sulle
parole davvero predittive (es. 'diventera' -> 're'), e non sugli articoli.
Il modello e' importato da modello.py (classe condivisa).
==============================================================================
"""
import numpy as np
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from comune import FRASI, Vocabolario, costruisci_esempi
from modello import ModelloAttention

vocab = Vocabolario(FRASI)
C = 4
m = ModelloAttention(vocab, C=C, D=16)
X, Y = costruisci_esempi(FRASI, vocab, C)

def mostra_attention(parole):
    ids = m._ctx_ids(parole)
    ctx, attn, _ = m.contesto(np.array([ids]), ritorna_attn=True)
    probs, _, _ = m.forward(np.array([ids]))
    pred = vocab.id2tok[int(np.argmax(probs[0]))]
    coppie = " | ".join(f"{vocab.id2tok[i]}:{a:.2f}" for i, a in zip(ids, attn[0]))
    print(f"[{coppie}] -> '{pred}'")

if __name__ == "__main__":
    print(f"Vocab {vocab.V} | C={C}\n--- TRAINING ---")
    m.train(X, Y, verbose=True)
    print("\n--- PESI DI ATTENTION ---")
    for p in [["il","re","governa","il"], ["il","principe","diventera"],
              ["l","uomo","lavora","nel"], ["la","regina","e","una"]]:
        mostra_attention(p)


# ==============================================================================
# ESERCIZI
# ==============================================================================
# Prova a risolverli modificando questo file (o una copia). Le soluzioni non
# sono fornite: l'obiettivo e' sperimentare e osservare i numeri.
#
# 1. (base) Stampa i pesi di attention per 3 contesti nuovi: su quali parole
#    si concentra il modello? C'e' un pattern (verbi vs articoli)?
# 2. (medio) Azzera Wq (query nulla): cosa succede ai pesi di attention?
#    (diventano uniformi -> torni alla media della lezione 1.2!)
# 3. (sfida) Aggiungi una SECONDA testa di attention (dividi D in due meta')
#    e confronta la loss. E' il primo passo verso il multi-head.
#
# ==============================================================================
