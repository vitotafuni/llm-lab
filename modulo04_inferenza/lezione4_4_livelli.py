"""
==============================================================================
 LEZIONE 4.4 — A 2 BIT, CIO' CHE CONTA E' DOVE METTI I LIVELLI (non quanti bit usi)
==============================================================================

LA DOMANDA NATA DALLA DISCUSSIONE
---------------------------------
"Posso descrivere una cosa complessa con pezzi semplici, come un cerchio con
una spezzata di tanti segmenti piccoli?" Si', MA con un budget fisso di 2 bit
non puoi usare PIU' segmenti (sarebbero piu' bit, piu' memoria). Quello che
puoi fare e' METTERE I SEGMENTI NEI POSTI GIUSTI. Questo file lo dimostra coi
numeri su una matrice di pesi vera (la W del nostro modello).

IL BUDGET
---------
2 bit = 4 valori distinti per peso. Punto fermo. Le tre strategie qui sotto
spendono TUTTE lo stesso budget; cambia solo DOVE piazzano i 4 valori.

LE TRE STRATEGIE
----------------
A) UNIFORME (la spezzata ingenua)
   I 4 livelli sono equispaziati tra -max e +max. Semplice ma spreca: se i
   pesi sono addensati vicino a zero, quasi tutti cadono tra due livelli
   lontani e vengono approssimati male.

B) NON-UNIFORME (la spezzata intelligente, k-means 1D)
   Mettiamo i 4 livelli DOVE STANNO i pesi: li troviamo con k-means (4
   centroidi). Tre possono finire vicino a zero (dove c'e' la massa) e uno
   lontano per gli outlier. Stesso budget di 2 bit, ma i livelli "seguono"
   la distribuzione. E' la tua spezzata che mette i vertici dove la curva
   piega.

C) VETTORIALE A COPPIE (la spezzata in 2 dimensioni)
   Non quantizziamo un peso alla volta: prendiamo i pesi a COPPIE e mappiamo
   ogni coppia sul prototipo (centroide 2D) piu' vicino, scelto da un piccolo
   dizionario. Sfrutta la CORRELAZIONE tra pesi vicini, che il metodo
   per-singolo-peso butta via. A parita' di bit-per-peso puo' approssimare
   meglio, perche' descrive PUNTI nello spazio invece di numeri isolati.

   Conto dei bit (per essere onesti): con un dizionario di K prototipi per
   COPPIA di pesi, spendi log2(K) bit ogni 2 pesi = log2(K)/2 bit per peso.
   Per stare a "2 bit per peso" servono log2(K)/2 = 2 -> K = 16 prototipi.
   Usiamo K=16: e' davvero un budget di 2 bit per peso, confronto leale.

COSA MISURIAMO
--------------
L'errore di ricostruzione dei pesi e l'errore sull'USCITA y = ctx @ W (cio'
che conta per il modello). Stesso budget, tre modi di spenderlo.
==============================================================================
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from comune import FRASI, Vocabolario, costruisci_esempi
from modello import ModelloAttention


# --- A) uniforme -----------------------------------------------------------
def quant_uniforme(w, bit=2):
    livelli = 2 ** bit
    lo, hi = w.min(), w.max()
    griglia = np.linspace(lo, hi, livelli)
    idx = np.abs(w[..., None] - griglia).argmin(axis=-1)
    return griglia[idx]


# --- B) non-uniforme: k-means 1D -------------------------------------------
def kmeans_1d(valori, k, iter=50, seed=0):
    rng = np.random.default_rng(seed)
    c = rng.choice(valori, size=k, replace=False).astype(float)
    for _ in range(iter):
        d = np.abs(valori[:, None] - c[None, :])
        asseg = d.argmin(axis=1)
        for j in range(k):
            membri = valori[asseg == j]
            if len(membri):
                c[j] = membri.mean()
    return np.sort(c)

def quant_non_uniforme(w, bit=2):
    k = 2 ** bit
    centroidi = kmeans_1d(w.ravel(), k)
    idx = np.abs(w[..., None] - centroidi).argmin(axis=-1)
    return centroidi[idx]


# --- C) vettoriale a coppie (k-means 2D) -----------------------------------
def kmeans_2d(punti, k, iter=50, seed=0):
    rng = np.random.default_rng(seed)
    c = punti[rng.choice(len(punti), size=k, replace=False)].astype(float)
    for _ in range(iter):
        d = ((punti[:, None, :] - c[None, :, :]) ** 2).sum(-1)
        asseg = d.argmin(axis=1)
        for j in range(k):
            membri = punti[asseg == j]
            if len(membri):
                c[j] = membri.mean(axis=0)
    return c

def quant_vettoriale(W, bit=2):
    # K prototipi per COPPIA -> log2(K)/2 bit per peso. bit=2 -> K=16.
    K = 2 ** (2 * bit)
    flat = W.ravel()
    if len(flat) % 2 == 1:               # pad se dispari
        flat = np.append(flat, 0.0)
    coppie = flat.reshape(-1, 2)
    proto = kmeans_2d(coppie, K)
    d = ((coppie[:, None, :] - proto[None, :, :]) ** 2).sum(-1)
    idx = d.argmin(axis=1)
    ric = proto[idx].reshape(-1)
    return ric[:W.size].reshape(W.shape)


def err_pesi(W, Wq):
    return float(np.abs(W - Wq).mean())

def err_uscita(ctx, W, Wq):
    return float((((ctx @ W) - (ctx @ Wq)) ** 2).mean())


if __name__ == "__main__":
    np.random.seed(0)
    vocab = Vocabolario(FRASI)
    m = ModelloAttention(vocab, C=4, D=16)
    X, Y = costruisci_esempi(FRASI, vocab, 4)
    m.train(X, Y, verbose=False)
    W = m.W.copy()
    ctx, _ = m.contesto(X)

    print(f"Matrice W {W.shape} | budget: 2 bit per peso (4 valori)\n")
    print(f"{'strategia':>26} | {'err.pesi':>9} | {'err.uscita':>11}")
    print("-" * 54)

    Wa = quant_uniforme(W, 2)
    print(f"{'A) uniforme (ingenua)':>26} | {err_pesi(W,Wa):>9.4f} | {err_uscita(ctx,W,Wa):>11.4f}")

    Wb = quant_non_uniforme(W, 2)
    print(f"{'B) non-uniforme (kmeans)':>26} | {err_pesi(W,Wb):>9.4f} | {err_uscita(ctx,W,Wb):>11.4f}")

    Wc = quant_vettoriale(W, 2)
    print(f"{'C) vettoriale a coppie':>26} | {err_pesi(W,Wc):>9.4f} | {err_uscita(ctx,W,Wc):>11.4f}")

    print("-" * 54)
    print("\nLettura:")
    print(" - stesso budget (2 bit/peso), errori diversi: conta DOVE metti i livelli.")
    print(" - B mette i 4 livelli dove stanno i pesi (la spezzata intelligente)")
    print("   e batte A che li mette equispaziati (la spezzata ingenua).")
    print(" - C descrive COPPIE di pesi con prototipi 2D: sfrutta la correlazione")
    print("   tra pesi vicini, che A e B ignorano trattando i pesi isolati.")
    print("\n - Resta vero il muro: nessuna e' 'senza perdite'. Ma a parita' di")
    print("   2 bit la qualita' recuperabile dipende enormemente dalla strategia.")
    print("   La tua spezzata aveva ragione: non piu' segmenti, ma meglio piazzati.")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# Prova a risolverli modificando questo file (o una copia). Le soluzioni non
# sono fornite: l'obiettivo e' sperimentare e osservare i numeri.
#
# 1. (base) Stampa i 4 centroidi trovati dal k-means 1D: dove si sono messi
#    rispetto alla distribuzione dei pesi? (istogramma con np.histogram)
# 2. (medio) Prova la vettoriale a TERZINE (K=64 prototipi = 2 bit/peso):
#    batte le coppie? A che costo computazionale?
# 3. (sfida) Implementa una griglia non-uniforme FISSA (es. NF4-style, dai
#    quantili della gaussiana) senza k-means: quanto si avvicina al k-means
#    senza bisogno di 'addestrare' i centroidi?
#
# ==============================================================================
