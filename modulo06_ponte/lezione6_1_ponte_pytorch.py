"""
==============================================================================
 LEZIONE 6.1 — IL PONTE: da NumPy a PyTorch (stessa matematica, motore nuovo)
==============================================================================

PERCHE' QUESTA LEZIONE (e perche' SOLO ora)
-------------------------------------------
Per 24 lezioni il patto e' stato: NumPy puro, ogni gradiente scritto a mano,
zero magia. Quel patto ha comprato la comprensione. Ma ha un prezzo: il
NumPy su CPU non scala. Per addestrare un modello VERO (lezione 6.2) serve
un motore con autograd automatico e GPU: PyTorch.

Questa lezione e' il ponte, e ha una regola d'onore: dimostrare che di la'
dal ponte c'e' la STESSA matematica. Non "impariamo PyTorch": verifichiamo
che PyTorch calcola cio' che abbiamo gia' costruito a mano.

COSA CI REGALA PYTORCH (ora che sappiamo cosa c'e' sotto)
---------------------------------------------------------
1) AUTOGRAD: loss.backward() calcola TUTTI i gradienti. Ricordi la lezione
   04? Il nostro backward a mano aveva un bug (il seed sovrascritto) trovato
   solo col gradient check. L'autograd di PyTorch e' quel lavoro fatto una
   volta per tutte, testato da milioni di persone. Non e' magia: e'
   ESATTAMENTE la nostra classe T, industrializzata.
2) GPU: lo stesso codice gira su CUDA cambiando UNA riga (.to(device)).
   Dalla lezione 4.5 sai anche PERCHE' serve: banda e parallelismo.
3) nn.Module, ottimizzatori (Adam gia' pronto: lo abbiamo scritto a mano
   nella lezione 1.4!), DataLoader, checkpoint: l'ingegneria attorno.

IL CONTRATTO DI QUESTA LEZIONE
------------------------------
Reimplementiamo il ModelloAttention del laboratorio in PyTorch, lo
addestriamo sullo STESSO corpus, e verifichiamo tre cose:
  a) la loss converge allo stesso valore (~0.42: il limite e' l'ambiguita'
     del corpus, lezione 1.1, e non dipende dal motore);
  b) le predizioni combaciano con la versione NumPy;
  c) il backward: 40+ righe a mano (lezione 1.3) vs UNA riga qui.

NOTA SULL'IDENTITA' DEL LABORATORIO
-----------------------------------
I moduli 1-5 restano NumPy puro: e' li' che si capisce. Il modulo 6 e'
dichiaratamente fuori dal perimetro: serve `pip install torch`. Se torch
non c'e', la lezione lo dice e esce con garbo.
==============================================================================
"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    print("Questa lezione richiede PyTorch:  pip install torch")
    print("(I moduli 1-5 del laboratorio restano solo-NumPy; questo e' il ponte.)")
    sys.exit(0)

from comune import FRASI, Vocabolario, costruisci_esempi
from modello import ModelloAttention


# ----------------------------------------------------------------------------
# Lo STESSO modello della lib, riscritto in PyTorch.
# Confronta ogni riga con modello.py: la matematica e' identica.
# ----------------------------------------------------------------------------
class ModelloAttentionTorch(nn.Module):
    def __init__(self, V, C=4, D=16, seed=1):
        super().__init__()
        torch.manual_seed(seed)
        self.C, self.D = C, D
        self.E  = nn.Parameter(torch.randn(V, D) * 0.1)
        self.Wq = nn.Parameter(torch.randn(D, D) * 0.1)
        self.Wk = nn.Parameter(torch.randn(D, D) * 0.1)
        self.Wv = nn.Parameter(torch.randn(D, D) * 0.1)
        self.W  = nn.Parameter(torch.randn(D, V) * 0.1)

    def forward(self, Xb):                      # Xb: (N, C) indici
        emb = self.E[Xb]                        # (N, C, D)
        q = emb[:, -1, :] @ self.Wq             # (N, D)   query = ultima parola
        k = emb @ self.Wk                       # (N, C, D)
        v = emb @ self.Wv                       # (N, C, D)
        punteggi = torch.einsum('nd,ncd->nc', q, k) / (self.D ** 0.5)
        attn = F.softmax(punteggi, dim=-1)
        ctx = torch.einsum('nc,ncd->nd', attn, v)
        return ctx @ self.W                     # logits (N, V)


if __name__ == "__main__":
    np.random.seed(0)
    vocab = Vocabolario(FRASI)
    X, Y = costruisci_esempi(FRASI, vocab, 4)

    # --- riferimento: la versione NumPy del laboratorio ----------------------
    print("--- 1) la versione NumPy del laboratorio (il riferimento) ---")
    m_np = ModelloAttention(vocab, C=4, D=16)
    m_np.train(X, Y, passi=4000, verbose=False)
    probs, _, _ = m_np.forward(X)
    loss_np = -np.log(probs[np.arange(len(X)), Y] + 1e-9).mean()
    print(f"    loss finale NumPy:   {loss_np:.4f}")

    # --- la versione PyTorch --------------------------------------------------
    print("\n--- 2) la versione PyTorch (stessa matematica) ---")
    m_pt = ModelloAttentionTorch(vocab.V, C=4, D=16)
    Xt = torch.tensor(X, dtype=torch.long)
    Yt = torch.tensor(Y, dtype=torch.long)
    opt = torch.optim.SGD(m_pt.parameters(), lr=0.5)   # come il nostro train()
    for passo in range(4000):
        logits = m_pt(Xt)
        loss = F.cross_entropy(logits, Yt)   # la nostra cross-entropy, pronta
        opt.zero_grad()
        loss.backward()      # <-- QUESTA riga sostituisce ~40 righe di backward
        opt.step()           #     scritto a mano nella lezione 1.3. Non e' magia:
    #                              e' la classe T della lezione 1.4, industriale.
    print(f"    loss finale PyTorch: {loss.item():.4f}")

    # --- il contratto: i due motori dicono le stesse cose? -------------------
    print("\n--- 3) VERIFICA DI EQUIVALENZA ---")
    print(f"    differenza di loss: {abs(loss.item() - loss_np):.4f}"
          f"   (entrambe al limite ~0.42 imposto dall'ambiguita' del corpus)")

    def predici_pt(parole, k=1):
        ids = m_np._ctx_ids(parole)             # riusiamo il padding della lib
        with torch.no_grad():
            p = F.softmax(m_pt(torch.tensor([ids])), dim=-1)[0]
        top = torch.argsort(p, descending=True)[:k]
        return [vocab.id2tok[int(i)] for i in top]

    print(f"\n    {'contesto':28s} | {'NumPy':>12s} | {'PyTorch':>12s}")
    uguali = 0
    contesti = [["il","principe","diventera"], ["la"], ["il","re","governa","il"],
                ["l","uomo","lavora","nel"], ["il","re","ama","la"]]
    for c in contesti:
        pn = m_np.predici(c, 1)[0][0]
        pt = predici_pt(c)[0]
        uguali += (pn == pt)
        print(f"    {' '.join(c):28s} | {pn:>12s} | {pt:>12s}")
    print(f"\n    predizioni identiche: {uguali}/{len(contesti)}")

    print("\n--- LA LEZIONE ---")
    print(" Stessa matematica, motore diverso, stesse conclusioni. Ora sai")
    print(" leggere ogni riga di PyTorch perche' l'hai gia' scritta a mano:")
    print(" F.softmax e' la lezione 1.1, loss.backward() e' la classe T della")
    print(" lezione 1.4, torch.optim.Adam e' l'Adam della lezione 1.4. Il ponte")
    print(" e' attraversato: la lezione 6.2 lo usa per un modello VERO.")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# 1. (base) Sostituisci SGD con torch.optim.Adam(lr=0.02): converge in meno
#    passi? Confronta con l'Adam scritto a mano nella lezione 1.4.
# 2. (medio) Aggiungi device = "cuda" if torch.cuda.is_available() else "cpu"
#    e sposta modello e dati con .to(device). Su GPU, misura lo speedup a
#    D=256: perche' a D=16 non si vede? (lezione 4.5: overhead vs parallelismo)
# 3. (sfida) Fai il gradient check di PyTorch contro la nostra lib: stesso
#    input, stessi pesi iniziali copiati a mano, UN passo di training per
#    entrambi, e confronta i gradienti di W. Devono combaciare alla 6a cifra.
# ==============================================================================
