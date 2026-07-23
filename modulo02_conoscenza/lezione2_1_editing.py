"""
==============================================================================
 LEZIONE 2.1 — MODIFICA CHIRURGICA DEI PESI (model editing)
==============================================================================

OBIETTIVO
---------
Cambiare UN fatto nel modello intervenendo direttamente sui pesi, senza
riaddestrare e senza mettere nulla nel contesto. Esempio dimostrativo:
forzare il modello a dire "schiavo" dove diceva "re" (dopo "il").
Solo quella associazione cambia; il resto resta intatto.

Questo e' un caso di CONTINUAL LEARNING risolto per costruzione: calcoliamo
la modifica di NORMA MINIMA, cioe' il piu' piccolo spostamento dei pesi che
fa il lavoro -> il "catastrophic forgetting" e' minimizzato by design.

LA MATEMATICA (minimi quadrati vincolati)
-----------------------------------------
La proiezione finale produce i punteggi sui token cosi':
        logits = Wᵀ · k          (W ha forma D x V, k e' la rappresentazione)
dove k = rappresentazione di contesto per "dopo il" (una "chiave").

Vogliamo un nuovo W' = W + ΔW tale che, PER QUELLA chiave k, il punteggio del
token "schiavo" superi quello di "re". Tra gli infiniti ΔW possibili scegliamo
quello di norma di Frobenius minima che impone il nuovo output desiderato t
sulla chiave k:

        minimizza ||ΔW||²   soggetto a   (W+ΔW)ᵀ k = t

La soluzione in forma chiusa (moltiplicatori di Lagrange) e':

        ΔWᵀ = (t - Wᵀk) · kᵀ / (kᵀk)

Interpretazione: e' un aggiornamento di RANGO 1. Spinge l'output verso il
target t SOLO lungo la direzione k. Una chiave k' quasi ortogonale a k
(k'ᵀk ≈ 0) e' quasi non toccata -> ecco perche' gli altri fatti sopravvivono.

In lezione 2.1 non riscriviamo TUTTO t: cambiamo solo le due componenti che ci
interessano (alza "schiavo", abbassa "re"), lasciando il resto invariato.
Questa e' l'essenza di metodi reali come ROME/MEMIT, che agiscono sulle
matrici feed-forward dei Transformer trattate come memorie associative.

DA OSSERVARE
------------
- PRIMA: dopo "il" -> "re".
- DOPO l'edit: dopo "il" -> "schiavo".
- CONTROLLO COLLATERALE: "il principe diventera" -> "re" resta invariato,
  perche' la sua chiave e' diversa. Misuriamo anche quanto e' piccolo l'edit.
==============================================================================
"""
import numpy as np
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from comune import FRASI, Vocabolario, costruisci_esempi
from modello import ModelloAttention


def aggiungi_token(vocab, nuovo):
    """Estende il vocabolario con un token mai visto (qui 'schiavo')."""
    if nuovo in vocab.tok2id:
        return
    vocab.lista.append(nuovo)
    vocab.tok2id[nuovo] = len(vocab.lista) - 1
    vocab.id2tok[len(vocab.lista) - 1] = nuovo
    vocab.V += 1


def edit_norma_minima(m, chiave, id_su, id_giu, forza=8.0):
    """Applica ΔW di rango 1 che alza il punteggio di id_su e abbassa id_giu
    PER la rappresentazione 'chiave', col minimo spostamento possibile.

    chiave k : vettore (D,)
    target   : vogliamo logits[id_su] alto, logits[id_giu] basso.
    """
    k = chiave
    logits = m.W.T @ k                      # output attuale (V,)
    target = logits.copy()
    target[id_su]  = logits.max() + forza   # porta 'schiavo' in cima
    target[id_giu] = logits.min() - forza   # spinge 're' in fondo

    delta = target - logits                 # (V,) quanto cambiare l'output
    # ΔWᵀ = delta · kᵀ / (kᵀk)  ->  ΔW = k · deltaᵀ / (kᵀk)
    dW = np.outer(k, delta) / (k @ k + 1e-9)   # (D, V)
    m.W = m.W + dW
    return np.linalg.norm(dW)               # quanto e' "grande" l'intervento


if __name__ == "__main__":
    vocab = Vocabolario(FRASI)
    C = 4
    m = ModelloAttention(vocab, C=C, D=16)
    X, Y = costruisci_esempi(FRASI, vocab, C)
    print("--- TRAINING DEL MODELLO BASE ---")
    m.train(X, Y, verbose=True)

    # aggiungiamo il token nuovo e gli diamo un embedding (serve per coerenza,
    # ma l'edit agisce su W: e' W a decidere l'output)
    aggiungi_token(vocab, "schiavo")
    # estendi le matrici che dipendono da V (E righe, W colonne)
    m.E = np.vstack([m.E, np.random.randn(1, m.D) * 0.1])
    m.W = np.hstack([m.W, np.random.randn(m.D, 1) * 0.1])
    m.V = vocab.V

    print("\n--- PRIMA DELL'EDIT ---")
    print("dopo 'il':", m.predici(["il"]))
    print("dopo 'il principe diventera':", m.predici(["il", "principe", "diventera"]))
    print("dopo 'la':", m.predici(["la"]))

    # la CHIAVE: la rappresentazione di contesto per "dopo il"
    k = m.rappresentazione(["il"])
    norma = edit_norma_minima(m, k,
                              id_su=vocab.tok2id["schiavo"],
                              id_giu=vocab.tok2id["re"])

    print(f"\n--- EDIT APPLICATO (norma ΔW = {norma:.4f}) ---")
    print("dopo 'il':", m.predici(["il"]))

    print("\n--- CONTROLLO: gli altri fatti sono intatti? ---")
    print("dopo 'il principe diventera':", m.predici(["il", "principe", "diventera"]))
    print("dopo 'la':", m.predici(["la"]))
    print("dopo 'l uomo lavora nel':", m.predici(["l", "uomo", "lavora", "nel"]))
    # --- DIAGNOSI DEL COLLATERALE ------------------------------------------
    # "il principe diventera" e' cambiato anche lui! Non e' un bug: e' IL
    # problema vero del model editing. La sua chiave NON e' ortogonale a
    # quella di "dopo il" (condividono la direzione che predice 're'), quindi
    # l'edit "cola" anche su di lei. Misuriamolo:
    k_il = m.rappresentazione(["il"])
    k_div = m.rappresentazione(["il", "principe", "diventera"])
    cos = (k_il @ k_div) / (np.linalg.norm(k_il) * np.linalg.norm(k_div))
    print("\n--- PERCHE' e' colato? ---")
    print(f"coseno tra la chiave di 'il' e quella di 'diventera': {cos:.2f}")
    print("Piu' e' vicino a 1, piu' i due fatti condividono direzione,")
    print("piu' un edit sull'uno tocca l'altro. Con chiavi ortogonali (cos~0)")
    print("il collaterale sparisce. E' il limite reale di ROME/MEMIT & co.:")
    print("isolare un fatto e' difficile quando le rappresentazioni si somigliano.")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# Prova a risolverli modificando questo file (o una copia). Le soluzioni non
# sono fornite: l'obiettivo e' sperimentare e osservare i numeri.
#
# 1. (base) Cambia il fatto editato: forza 'la' -> 'strega' invece di
#    'il' -> 'schiavo'. Il collaterale colpisce fatti diversi?
# 2. (medio) Misura il coseno tra la chiave editata e TUTTE le altre chiavi
#    del corpus: prevedi quali fatti si romperanno PRIMA di applicare l'edit.
# 3. (sfida) Riduci la 'forza' dell'edit finche' il collaterale sparisce:
#    il fatto nuovo sopravvive? Traccia il trade-off forza/collaterale.
#
# ==============================================================================
