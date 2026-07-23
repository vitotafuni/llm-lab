"""
==============================================================================
 LEZIONE 4.3 — ALLENARE IL MODELLO ALLA LIMITAZIONE (Quantization-Aware Training, QAT)
==============================================================================

LA TUA INTUIZIONE (ed e' giusta)
--------------------------------
"Invece di addestrare a piena precisione e POI tagliare a 2 bit (rendendo
stupido un modello forte), allenarlo FIN DALL'INIZIO a ragionare con la
limitazione, cosi' resta forte." Questa tecnica esiste e si chiama
QUANTIZATION-AWARE TRAINING (QAT).

LA DIFFERENZA CON lezione 4.2 (PTQ)
--------------------------
- PTQ (lezione 4.2): addestri normale, poi quantizzi. Veloce, ma a 2 bit perdi tanto
  perche' i pesi non erano "preparati" a vivere su 4 livelli.
- QAT (lezione 4.3): durante il training, simuli la quantizzazione nel forward, cosi'
  i pesi si DISPONGONO gia' bene sulla griglia grossolana. Il modello impara
  a essere bravo NONOSTANTE i pochi livelli. Resta forte perche' non viene
  degradato dopo: nasce robusto.

IL TRUCCO TECNICO: "fake quantization" + Straight-Through Estimator (STE)
-----------------------------------------------------------------------
Problema: la quantizzazione (arrotondamento) ha derivata zero quasi ovunque,
quindi il gradiente non passerebbe e il training si bloccherebbe.
Soluzione (STE): nel FORWARD usi i pesi quantizzati (il modello "sente" la
limitazione); nel BACKWARD fai finta che la quantizzazione sia l'identita'
(lasci passare il gradiente come se nulla fosse). Cosi':
   - il forward e' realistico (pesi su 4 livelli),
   - il backward aggiorna i pesi a piena precisione,
   - i pesi a piena precisione, passo dopo passo, si SPOSTANO in posizioni che
     dopo la quantizzazione danno un buon modello.
A fine training i pesi a piena precisione sono "amici della griglia": quando
li quantizzi davvero, perdi pochissimo.

L'ESPERIMENTO
-------------
Stesso modello, stesso compito. Confrontiamo a 2 bit:
   A) PTQ : addestra a piena precisione, poi quantizza a 2 bit.
   B) QAT : addestra simulando la quantizzazione a 2 bit (STE), poi quantizza.
Misuriamo la LOSS finale a 2 bit reali. Se la tua intuizione e' giusta, QAT
deve avere loss piu' bassa: lo stesso budget di 2 bit, ma "speso meglio".

NB: e' un giocattolo, ma il meccanismo (fake-quant nel forward, STE nel
backward) e' ESATTAMENTE quello dei modelli veri addestrati in QAT.
==============================================================================
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from comune import FRASI, Vocabolario, costruisci_esempi, softmax


def fake_quant(w, bit):
    """Quantizza e ricostruisce (per-canale su colonne). Nel forward usiamo
    QUESTO; nel backward trattiamo l'operazione come identita' (STE)."""
    livelli = max(2 ** (bit - 1) - 1, 1)
    scala = np.abs(w).max(axis=0, keepdims=True) / livelli + 1e-12
    q = np.clip(np.round(w / scala), -livelli, livelli)
    return q * scala


class ModelloQAT:
    """Modello minimale (embedding medio + proiezione W) per isolare il
    confronto PTQ vs QAT sulla matrice W. Teniamo l'attention fuori per
    chiarezza: il punto e' la quantizzazione di W."""
    def __init__(self, vocab, C=3, D=16, seed=0):
        rng = np.random.default_rng(seed)
        self.vocab = vocab; self.C = C; self.D = D; self.V = vocab.V
        self.E = rng.standard_normal((self.V, D)) * 0.1
        self.W = rng.standard_normal((D, self.V)) * 0.1

    def contesto(self, Xb):
        return self.E[Xb].mean(axis=1)        # media degli embedding (N, D)

    def forward(self, Xb, bit=None):
        h = self.contesto(Xb)
        W_eff = fake_quant(self.W, bit) if bit else self.W   # fake-quant nel forward
        return h, softmax(h @ W_eff), W_eff

    def train(self, X, Y, passi=3000, lr=0.5, bit=None):
        """bit=None -> training normale (per PTQ).
           bit=k    -> QAT: forward con pesi quantizzati a k bit, STE nel backward."""
        N = len(X)
        for p in range(passi + 1):
            h, probs, W_eff = self.forward(X, bit=bit)
            loss = -np.log(probs[np.arange(N), Y] + 1e-9).mean()
            dlogits = probs.copy(); dlogits[np.arange(N), Y] -= 1; dlogits /= N
            # STE: il gradiente passa attraverso fake_quant come se fosse identita',
            # quindi aggiorniamo self.W (piena precisione) usando dW calcolato
            # con W_eff nel forward ma propagato a W "dritto".
            dW = h.T @ dlogits
            dh = dlogits @ W_eff.T                 # (N, D)
            self.W -= lr * dW
            # la media distribuisce il gradiente sui C token del contesto
            demb = np.repeat(dh[:, None, :], self.C, axis=1) / self.C
            np.add.at(self.E, X, -lr * demb)
        return loss

    def loss_a_bit(self, X, Y, bit):
        """Loss usando i pesi REALMENTE quantizzati a 'bit'."""
        N = len(X)
        h = self.contesto(X)
        probs = softmax(h @ fake_quant(self.W, bit))
        return -np.log(probs[np.arange(N), Y] + 1e-9).mean()


if __name__ == "__main__":
    vocab = Vocabolario(FRASI)
    C = 3
    X, Y = costruisci_esempi(FRASI, vocab, C)
    BIT = 2

    # A) PTQ: addestra a piena precisione, poi quantizza
    mA = ModelloQAT(vocab, C=C, D=16, seed=0)
    mA.train(X, Y, passi=3000, lr=0.5, bit=None)
    loss_fp = mA.loss_a_bit(X, Y, bit=32)        # ~ piena precisione
    loss_ptq = mA.loss_a_bit(X, Y, bit=BIT)      # quantizzato dopo

    # B) QAT: addestra simulando 2 bit (STE), poi quantizza
    mB = ModelloQAT(vocab, C=C, D=16, seed=0)
    mB.train(X, Y, passi=3000, lr=0.5, bit=BIT)
    loss_qat = mB.loss_a_bit(X, Y, bit=BIT)

    print("CONFRONTO PTQ vs QAT a 2 bit (loss: piu' bassa = meglio)\n")
    print(f"  modello a piena precisione (riferimento) : loss = {loss_fp:.4f}")
    print(f"  A) PTQ  (addestra fp, poi taglia a 2 bit): loss = {loss_ptq:.4f}")
    print(f"  B) QAT  (addestra GIA' a 2 bit, poi usa) : loss = {loss_qat:.4f}")

    migl = (loss_ptq - loss_qat) / loss_ptq * 100
    print(f"\n  QAT migliora la loss a 2 bit del {migl:.0f}% rispetto a PTQ.")
    print("\nLettura:")
    print(" - tagliare a 2 bit DOPO (PTQ) degrada molto: i pesi non erano")
    print("   preparati a vivere su 4 soli livelli.")
    print(" - allenare GIA' a 2 bit (QAT) dispone i pesi sulla griglia: lo")
    print("   stesso budget di 2 bit rende molto di piu'. La tua intuizione")
    print("   -- abituare il modello alla limitazione per restare forte -- e'")
    print("   esattamente cio' che fa il QAT nei modelli veri.")
    print("\nNB importante: QAT richiede di (ri)addestrare, quindi servono dati.")
    print(" Se i dati originali non ci sono, si ripiega su PTQ (lezione 4.2) o su QAT")
    print(" con un dataset surrogato. Non esiste pasto gratis a 2 bit.")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# Prova a risolverli modificando questo file (o una copia). Le soluzioni non
# sono fornite: l'obiettivo e' sperimentare e osservare i numeri.
#
# 1. (base) Prova QAT a 4 bit: il vantaggio su PTQ si riduce rispetto ai
#    2 bit? Perche'? (a 4 bit PTQ perde gia' poco)
# 2. (medio) Fai QAT a 2 bit ma valuta a 4 bit e viceversa: il modello
#    'allenato alla limitazione' e' robusto anche ad altre griglie?
# 3. (sfida) Implementa un QAT 'parziale': solo W passa per fake_quant,
#    E resta in fp. Basta per recuperare la qualita'?
#
# ==============================================================================
