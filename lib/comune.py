"""
==============================================================================
 comune.py — CODICE CONDIVISO DEL PROGETTO
==============================================================================

A cosa serve questo file
------------------------
Tutti i file lezione 1.1..lezione 2.4 usano lo stesso micro-corpus, la stessa tokenizzazione e
le stesse funzioni di base (softmax, costruzione degli esempi, ispezione
degli embedding). Invece di ricopiarle in ogni file, le mettiamo qui una
volta sola e le importiamo:

    from comune import FRASI, Vocabolario, softmax, costruisci_esempi

Cosi' i file vX contengono SOLO la cosa nuova che vogliono insegnare, e il
codice di contorno non distrae.

Contenuto
---------
- FRASI ............ il corpus di addestramento.
- Vocabolario ...... oggetto che fa testo<->numeri (token <-> id).
- softmax .......... trasforma punteggi in probabilita'.
- costruisci_esempi  crea le coppie (contesto -> token successivo).
- embedding_simili / analogia: ispezione dei concetti emergenti.
==============================================================================
"""

import numpy as np

# --- il corpus --------------------------------------------------------------
FRASI = [
    "il re governa il regno", "la regina governa il regno",
    "il principe diventera re", "la principessa diventera regina",
    "il re ama la regina", "la regina ama il re",
    "il principe ama la principessa", "la principessa ama il principe",
    "l uomo lavora nel campo", "la donna lavora nel campo",
    "il re e un uomo regale", "la regina e una donna regale",
    "il principe e un uomo giovane", "la principessa e una donna giovane",
    "l uomo comune saluta il re", "la donna comune saluta la regina",
]

PAD = "<pad>"


class Vocabolario:
    """Mappa parole <-> indici interi. Include un token speciale <pad>
    usato per riempire i contesti piu' corti della finestra."""

    def __init__(self, frasi, con_pad=True):
        parole = " ".join(frasi).split()
        base = ([PAD] if con_pad else []) + parole
        self.lista = sorted(set(base))
        self.tok2id = {t: i for i, t in enumerate(self.lista)}
        self.id2tok = {i: t for t, i in self.tok2id.items()}
        self.V = len(self.lista)
        self.pad_id = self.tok2id.get(PAD)

    def aggiungi_token(self, nuovo):
        """Registra un token mai visto e ritorna il suo id.
        (Usato nelle lezioni su editing e token nuovi; NON estende le matrici
        del modello: per quello vedi ModelloAttention.estendi_per_token.)"""
        if nuovo in self.tok2id:
            return self.tok2id[nuovo]
        nuovo_id = len(self.lista)
        self.lista.append(nuovo)
        self.tok2id[nuovo] = nuovo_id
        self.id2tok[nuovo_id] = nuovo
        self.V += 1
        return nuovo_id

    def codifica(self, parole):
        return [self.tok2id[p] for p in parole]

    def decodifica(self, ids):
        return [self.id2tok[int(i)] for i in ids]

    def __len__(self):
        return self.V


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def costruisci_esempi(frasi, vocab, C):
    """Finestra mobile: per ogni posizione, gli ultimi C token (riempiti a
    sinistra con <pad>) -> il token successivo. C=1 riproduce il bigram."""
    X, Y = [], []
    for f in frasi:
        ids = vocab.codifica(f.split())
        for i in range(1, len(ids)):
            ctx = ids[max(0, i - C):i]
            ctx = [vocab.pad_id] * (C - len(ctx)) + ctx
            X.append(ctx)
            Y.append(ids[i])
    return np.array(X), np.array(Y)


def embedding_simili(E, vocab, parola, k=4):
    """Token piu' vicini (coseno) nello spazio degli embedding."""
    v = E[vocab.tok2id[parola]]
    sim = (E @ v) / (np.linalg.norm(E, axis=1) * np.linalg.norm(v) + 1e-9)
    return [(vocab.id2tok[j], round(float(sim[j]), 2))
            for j in np.argsort(sim)[::-1] if vocab.id2tok[j] != parola][:k]


def analogia(E, vocab, a, meno, piu_, k=4):
    """a - meno + piu_  -> token piu' vicini al vettore risultante."""
    r = E[vocab.tok2id[a]] - E[vocab.tok2id[meno]] + E[vocab.tok2id[piu_]]
    sim = (E @ r) / (np.linalg.norm(E, axis=1) * np.linalg.norm(r) + 1e-9)
    return [vocab.id2tok[j] for j in np.argsort(sim)[::-1][:k]]
