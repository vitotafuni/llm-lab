"""
==============================================================================
 modello.py — IL MODELLO CON ATTENTION, COME CLASSE RIUSABILE
==============================================================================

Perche' una classe
-------------------
Da lezione 2.1 in poi vogliamo PARTIRE da un modello gia' addestrato e poi
modificarlo (editing, LoRA, memoria esterna). Conviene quindi avere il
modello impacchettato in un oggetto con: forward, train, predici, e l'accesso
ai pesi interni.

Architettura (la stessa di lezione 1.3)
------------------------------
embedding del contesto -> attention a una testa -> proiezione finale W -> softmax.
  q = ultima parola @ Wq      (cosa cerco)
  k = ogni parola  @ Wk       (cosa offre)
  v = ogni parola  @ Wv       (informazione che porta)
  attn = softmax(q.k / sqrt(D))
  ctx  = somma pesata dei v
  probs = softmax(ctx @ W)

I pesi importanti per l'editing
-------------------------------
W (D x V) e' la "memoria associativa" finale: trasforma la rappresentazione
di contesto in punteggi sui token. E' qui che faremo la modifica chirurgica
in lezione 2.1: cambiando una colonna/uno spazio di W cambiamo cosa il modello produce
per una certa rappresentazione, senza ritoccare tutto il resto.
==============================================================================
"""

import numpy as np
from comune import softmax, costruisci_esempi


class ModelloAttention:
    def __init__(self, vocab, C=4, D=16, seed=1):
        rng = np.random.default_rng(seed)
        self.vocab = vocab
        self.C, self.D, self.V = C, D, vocab.V
        self.E  = rng.standard_normal((self.V, D)) * 0.1
        self.Wq = rng.standard_normal((D, D)) * 0.1
        self.Wk = rng.standard_normal((D, D)) * 0.1
        self.Wv = rng.standard_normal((D, D)) * 0.1
        self.W  = rng.standard_normal((D, self.V)) * 0.1

    # --- calcolo della rappresentazione di contesto -------------------------
    def contesto(self, Xb, ritorna_attn=False):
        """Da una matrice di contesti (N, C) alla rappresentazione (N, D)."""
        emb = self.E[Xb]
        q = emb[:, -1, :] @ self.Wq
        k = emb @ self.Wk
        v = emb @ self.Wv
        punteggi = np.einsum('nd,ncd->nc', q, k) / np.sqrt(self.D)
        attn = softmax(punteggi)
        ctx = np.einsum('nc,ncd->nd', attn, v)
        if ritorna_attn:
            return ctx, attn, (emb, q, k, v)
        return ctx, (emb, q, k, v)

    def forward(self, Xb):
        ctx, cache = self.contesto(Xb)
        probs = softmax(ctx @ self.W)
        return probs, ctx, cache

    # --- training -----------------------------------------------------------
    def train(self, X, Y, passi=4000, lr=0.5, verbose=False):
        N = len(X)
        for p in range(passi + 1):
            probs, ctx, (emb, q, k, v) = self.forward(X)
            loss = -np.log(probs[np.arange(N), Y] + 1e-9).mean()

            dlogits = probs.copy(); dlogits[np.arange(N), Y] -= 1; dlogits /= N
            dW   = ctx.T @ dlogits
            dctx = dlogits @ self.W.T

            attn = softmax(np.einsum('nd,ncd->nc',
                                     emb[:, -1, :] @ self.Wq, k) / np.sqrt(self.D))
            dattn = np.einsum('nd,ncd->nc', dctx, v)
            dv    = np.einsum('nc,nd->ncd', attn, dctx)
            dpunt = attn * (dattn - (dattn * attn).sum(axis=1, keepdims=True))
            dpunt /= np.sqrt(self.D)
            dq = np.einsum('nc,ncd->nd', dpunt, k)
            dk = np.einsum('nc,nd->ncd', dpunt, q)

            dWq = emb[:, -1, :].T @ dq
            dWk = np.einsum('ncd,nce->de', emb, dk)
            dWv = np.einsum('ncd,nce->de', emb, dv)
            demb = np.zeros_like(emb)
            demb += dk @ self.Wk.T
            demb += dv @ self.Wv.T
            demb[:, -1, :] += dq @ self.Wq.T

            self.W  -= lr * dW
            self.Wq -= lr * dWq; self.Wk -= lr * dWk; self.Wv -= lr * dWv
            np.add.at(self.E, X, -lr * demb)

            if verbose and p % 800 == 0:
                print(f"passo {p:4d}   loss = {loss:.4f}")
        return loss

    # --- utilita' di ispezione ---------------------------------------------
    def _ctx_ids(self, parole):
        ids = self.vocab.codifica(parole)[-self.C:]
        return [self.vocab.pad_id] * (self.C - len(ids)) + ids

    def predici(self, parole, k=3):
        ids = self._ctx_ids(parole)
        probs, _, _ = self.forward(np.array([ids]))
        top = np.argsort(probs[0])[::-1][:k]
        return [(self.vocab.id2tok[j], round(float(probs[0][j]), 2)) for j in top]

    def rappresentazione(self, parole):
        """La rappresentazione di contesto (N=1, D) per una sequenza:
        e' la 'chiave' su cui agisce l'editing (lezione sull'editing)."""
        ids = self._ctx_ids(parole)
        ctx, _ = self.contesto(np.array([ids]))
        return ctx[0]

    def estendi_per_token(self, nuovo, init="casuale", vicini=None, seed=None):
        """Aggiunge un token nuovo al vocabolario ED estende le matrici:
        una RIGA in E (embedding in ingresso), una COLONNA in W (uscita).

        init='casuale'      -> il token nasce ignorante.
        init='intelligente' -> riga/colonna = media dei token 'vicini'
                               (il token nasce gia' simile a parole note).
        Ritorna l'id del nuovo token. Centralizza la logica che nelle prime
        versioni del progetto era duplicata in 5 file diversi."""
        nuovo_id = self.vocab.aggiungi_token(nuovo)
        if nuovo_id < self.E.shape[0]:      # gia' presente nelle matrici
            return nuovo_id
        rng = np.random.default_rng(seed)
        if init == "intelligente" and vicini:
            idx = [self.vocab.tok2id[v] for v in vicini]
            riga = self.E[idx].mean(axis=0, keepdims=True)
            col  = self.W[:, idx].mean(axis=1, keepdims=True)
        else:
            riga = rng.standard_normal((1, self.D)) * 0.1
            col  = rng.standard_normal((self.D, 1)) * 0.1
        self.E = np.vstack([self.E, riga])
        self.W = np.hstack([self.W, col])
        self.V = self.vocab.V
        return nuovo_id


def costruisci_e_addestra(vocab, frasi, C=4, D=16, passi=4000, verbose=False):
    """Comodita': crea il modello, costruisce gli esempi dalle frasi date,
    addestra, e ritorna (modello, X, Y)."""
    m = ModelloAttention(vocab, C=C, D=D)
    X, Y = costruisci_esempi(frasi, vocab, C)
    m.train(X, Y, passi=passi, verbose=verbose)
    return m, X, Y
