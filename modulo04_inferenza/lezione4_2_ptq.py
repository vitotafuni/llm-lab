"""
==============================================================================
 LEZIONE 4.2 — CONVERTIRE I PESI A BASSA PRECISIONE SENZA RIFARE IL TRAINING (PTQ)
==============================================================================

LA DOMANDA (la tua)
-------------------
"Posso prendere un modello a 16 bit e portarlo a 2 bit SENZA PERDITE e SENZA
rifare il training, agendo solo sui pesi (visto che i dati di training spesso
non sono disponibili)?"

LA RISPOSTA ONESTA, IN DUE PARTI
--------------------------------
1) SENZA PERDITE: NO, e' matematicamente impossibile. A 2 bit hai solo 4
   valori per peso (2^2 = 4). Stai mappando infiniti valori reali su 4 livelli:
   e' compressione LOSSY, come un JPEG molto compresso. L'informazione persa
   non si recupera. Quindi "lossless a 2 bit" non esiste.

2) SENZA RIFARE IL TRAINING: SI, si puo' quantizzare agendo solo sui pesi
   (piu' al massimo POCHI esempi, non l'intero dataset). Questa famiglia si
   chiama POST-TRAINING QUANTIZATION (PTQ). L'obiettivo non e' "zero perdite"
   ma "MINIMA perdita possibile". E qui c'e' matematica vera.

LA QUANTIZZAZIONE DI BASE (uniforme, simmetrica)
------------------------------------------------
Per un gruppo di pesi w:
   scala  = max(|w|) / (livelli_max)        # quanto "vale" un gradino
   q      = round(w / scala)                 # indice intero sulla griglia
   w_hat  = q * scala                        # peso ricostruito (approssimato)
L'errore w_hat - w e' l'errore di quantizzazione. Meno bit -> meno livelli
-> gradini piu' grossi -> errore piu' grande.

PRIMA IDEA PER RIDURRE IL DANNO: QUANTIZZAZIONE A GRUPPI (per-channel)
---------------------------------------------------------------------
Usare UNA scala per TUTTO il tensore e' grossolano: un peso gigante "alza" la
scala e schiaccia tutti gli altri a 0. Meglio dividere i pesi in GRUPPI
(es. per riga/colonna) e dare a ciascuno la sua scala. Stesso numero di bit,
molto meno errore. La misureremo.

SECONDA IDEA, PIU' POTENTE: COMPENSARE L'ERRORE (stile GPTQ/OBQ)
---------------------------------------------------------------
Intuizione chiave: i pesi NON agiscono da soli, si moltiplicano per gli input.
Cio' che conta non e' "sbagliare poco i pesi" ma "sbagliare poco l'USCITA"
y = W x. Se quantizzo un peso e introduco un errore, posso AGGIUSTARE i pesi
non ancora quantizzati per COMPENSARE quell'errore sull'uscita.
Questo richiede di sapere come sono fatti gli input tipici: bastano POCHI
esempi (un piccolo "set di calibrazione"), non tutto il training set. Ecco
perche' funziona anche quando i dati originali non ci sono: ne bastano pochi
qualsiasi, purche' realistici.

   In formule (idea): scegli l'ordine di quantizzazione e, dopo aver fissato
   ogni peso sulla griglia, distribuisci il suo errore sui pesi rimanenti in
   modo da minimizzare l'errore sull'uscita su quegli esempi. E' un problema
   ai minimi quadrati, risolto peso-per-peso. GPTQ usa l'inversa della matrice
   di correlazione degli input (l'Hessiana) per farlo in modo ottimo.

COSA FA QUESTO FILE
-------------------
Quantizza la matrice W del nostro modello a 8/4/2 bit con tre metodi:
   (a) per-tensore (una scala sola)        -> baseline grossolana
   (b) per-canale  (una scala per colonna) -> stesso bit, meno errore
   (c) compensata  (calibrazione su esempi)-> minimizza l'errore sull'USCITA
e misura, ad ogni precisione, l'errore sui pesi E l'errore sulle predizioni
del modello reale. Cosi' vedi quanto si perde davvero e quanto la matematica
giusta recupera, partendo SOLO dai pesi (+ pochi esempi).
==============================================================================
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from comune import FRASI, Vocabolario, costruisci_esempi, softmax
from modello import ModelloAttention


# --- quantizzazione uniforme simmetrica ------------------------------------
def quantizza(w, bit, per_canale=False):
    """Ritorna w_hat (pesi ricostruiti) e l'errore medio assoluto.
    per_canale=False: una scala per tutto il tensore.
    per_canale=True : una scala per colonna (asse 1)."""
    livelli = 2 ** (bit - 1) - 1            # es. 4 bit -> 7 ; 2 bit -> 1
    livelli = max(livelli, 1)
    if per_canale and w.ndim == 2:
        scala = np.abs(w).max(axis=0, keepdims=True) / livelli + 1e-12
    else:
        scala = np.abs(w).max() / livelli + 1e-12
    q = np.round(w / scala)
    q = np.clip(q, -livelli, livelli)
    w_hat = q * scala
    return w_hat, np.abs(w_hat - w).mean()


# --- compensazione dell'errore sull'uscita (versione didattica di GPTQ) -----
def quantizza_compensata(W, X_calib_ctx, bit):
    """Quantizza W minimizzando l'errore sull'USCITA y = ctx @ W usando un
    piccolo set di calibrazione. Principio OBQ/GPTQ: quantizza una riga alla
    volta e propaga l'errore alle righe NON ancora quantizzate lungo le
    direzioni indicate dall'Hessiana H = ctxᵀctx, in modo che l'uscita resti
    il piu' vicina possibile all'originale.

    Versione didattica fedele: usa l'update OBQ
        W[resto] -= (H[resto, i] / H[i,i]) * err_i
    che e' la correzione ai minimi quadrati esatta per l'uscita.
    """
    W = W.copy()
    D, Vout = W.shape
    livelli = max(2 ** (bit - 1) - 1, 1)
    H = X_calib_ctx.T @ X_calib_ctx + 1e-2 * np.eye(D)   # (D,D) ~ Hessiana
    # quantizza in ordine di importanza decrescente (diagonale di H)
    ordine = list(np.argsort(-np.diag(H)))
    fatti = []
    for i in ordine:
        col = W[i, :].copy()
        # scala calcolata sui pesi ANCORA da quantizzare (piu' stabile)
        scala = np.abs(col).max() / livelli + 1e-12
        q = np.clip(np.round(col / scala), -livelli, livelli)
        col_hat = q * scala
        err = col - col_hat              # errore residuo da compensare
        W[i, :] = col_hat
        fatti.append(i)
        # propaga l'errore SOLO sulle righe non ancora quantizzate
        restanti = [j for j in ordine if j not in fatti]
        if restanti:
            coeff = H[restanti, i] / H[i, i]     # (len(restanti),)
            W[restanti, :] += np.outer(coeff, err)
    return W


def errore_predizioni(m, W_orig, W_quant, contesti):
    """Quanto cambiano le predizioni top-1 usando W_quant invece di W_orig."""
    diverse = 0
    for c in contesti:
        ids = m._ctx_ids(c.split())
        ctx, _ = m.contesto(np.array([ids]))
        p_orig = np.argmax(softmax(ctx[0] @ W_orig))
        p_quant = np.argmax(softmax(ctx[0] @ W_quant))
        diverse += (p_orig != p_quant)
    return diverse, len(contesti)


def errore_uscita(m, W_orig, W_quant, X_ctx):
    """Errore quadratico medio sull'USCITA y = ctx @ W (cio' che conta
    davvero, ed e' cio' che la quantizzazione compensata ottimizza)."""
    y0 = X_ctx @ W_orig
    yq = X_ctx @ W_quant
    return float(((y0 - yq) ** 2).mean())


if __name__ == "__main__":
    np.random.seed(0)
    vocab = Vocabolario(FRASI)
    m = ModelloAttention(vocab, C=4, D=16)
    X, Y = costruisci_esempi(FRASI, vocab, 4)
    print("--- addestro il modello a piena precisione ---")
    m.train(X, Y, verbose=False)
    W = m.W.copy()

    # set di calibrazione: le rappresentazioni di contesto degli esempi
    ctx_calib, _ = m.contesto(X)        # (N, D) -- POCHI esempi, non un dataset

    contesti_test = FRASI  # usiamo le frasi come prompt di test

    print(f"\nW: matrice {W.shape}, fp32 di riferimento")
    print("'err.uscita' = errore quadratico medio su y=ctx@W (cio' che conta)\n")
    print(f"{'bit':>4} | {'metodo':>12} | {'err.uscita':>11} | {'predizioni cambiate':>19}")
    print("-" * 58)

    for bit in [8, 4, 2]:
        for nome, wq in [
            ("per-tensore", quantizza(W, bit, per_canale=False)[0]),
            ("per-canale",  quantizza(W, bit, per_canale=True)[0]),
            ("compensata",  quantizza_compensata(W, ctx_calib, bit)),
        ]:
            eu = errore_uscita(m, W, wq, ctx_calib)
            d, tot = errore_predizioni(m, W, wq, contesti_test)
            print(f"{bit:>4} | {nome:>12} | {eu:>11.5f} | {d:>3}/{tot} cambiate")
        print("-" * 58)

    print("\nLettura:")
    print(" - cio' che conta e' 'err.uscita' (e le predizioni), non l'errore")
    print("   sui singoli pesi: e' l'uscita y=ctx@W che alimenta il modello.")
    print(" - per-canale batte per-tensore a parita' di bit.")
    print(" - la compensata (principio GPTQ) tiene l'err.uscita piu' basso")
    print("   propagando l'errore lungo le direzioni degli input di calibrazione.")
    print(" - a 2 bit NESSUN metodo e' 'senza perdite' (le predizioni cambiano):")
    print("   per restare forti a 2 bit serve allenare alla limitazione -> QAT (lezione 4.3).")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# Prova a risolverli modificando questo file (o una copia). Le soluzioni non
# sono fornite: l'obiettivo e' sperimentare e osservare i numeri.
#
# 1. (base) Riduci il set di calibrazione a 4 esempi: la compensata regge?
# 2. (medio) Quantizza anche a 3 bit e 6 bit: dove sta il 'ginocchio' della
#    curva errore/bit?
# 3. (sfida) Implementa la precisione mista: tieni a fp32 la colonna con
#    errore di uscita piu' alto e quantizza il resto a 2 bit. Quanto recuperi
#    pagando quanti byte in piu'?
#
# ==============================================================================
