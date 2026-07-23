"""
==============================================================================
 LEZIONE 2.5 — MEMIT: EDITING CHE PROTEGGE I FATTI VECCHI
==============================================================================

DA DOVE VENIAMO (il problema di lezione 2.1)
-----------------------------------
In lezione 2.1 forzavamo "re -> schiavo" spingendo l'output lungo la direzione della
chiave k del contesto. Funzionava, ma COLAVA: i fatti con rappresentazioni
simili (coseno alto con k) cambiavano anche loro. Avevamo misurato il danno
ma non risolto la causa.

L'IDEA DI MEMIT
---------------
Non basta dire "spingi verso il nuovo output". Bisogna anche dire
"...MA lascia invariato l'output su questi fatti che voglio preservare".
Si trasforma l'editing in un problema di minimi quadrati con DUE gruppi di
vincoli:
   (a) sui fatti NUOVI:       (W+ΔW) k_nuova  ≈  v_target     (cambia)
   (b) sui fatti DA TENERE:   (W+ΔW) k_tieni  ≈  W k_tieni    (non cambiare)

LA MATEMATICA (minimi quadrati regolarizzati)
---------------------------------------------
Mettiamo in colonna le chiavi da PRESERVARE (K0, una colonna per chiave) e le
chiavi NUOVE (K1) con i loro target desiderati (V1). Cerchiamo ΔW che:
   - su K1 produca V1 (i nuovi fatti),
   - su K0 mantenga V0 = W·K0 (i vecchi fatti).

La soluzione classica (tipo MEMIT/ROME) usa la matrice di covarianza delle
chiavi da preservare  C = K0 K0ᵀ  come "scudo": penalizza i cambiamenti nelle
direzioni dove vivono i fatti vecchi. In forma compatta, il ΔW che impone i
nuovi fatti minimizzando il disturbo sui vecchi e':

   ΔW = (V1 - W K1) · K1ᵀ · (C + K1 K1ᵀ)^(-1)

dove C = K0 K0ᵀ + λI  (la covarianza dei fatti da proteggere, λ regolarizza).

INTUIZIONE: (C + K1K1ᵀ)^(-1) "ruota" l'aggiornamento LONTANO dalle direzioni
occupate dai fatti vecchi. Dove un fatto vecchio vive (autovalore grande di C),
l'inverso e' piccolo -> li' si cambia poco. E' il "rispetto" esplicito dei
vecchi che in lezione 2.1 mancava.

COSA MISURIAMO
--------------
Stesso edit di lezione 2.1 (un fatto), ma stavolta passiamo a MEMIT le chiavi dei fatti
che vogliamo proteggere. Confrontiamo:
   - lezione 2.1 (rango 1, nessuna protezione): collaterale alto
   - lezione 2.5 MEMIT (con protezione):       collaterale ridotto
Numeri alla mano, sugli stessi fatti.
==============================================================================
"""
import numpy as np
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from comune import FRASI, Vocabolario, costruisci_esempi
from modello import ModelloAttention


def edit_v4_rango1(W, k, id_su, id_giu, forza=8.0):
    """L'editing di lezione 2.1: rango 1, nessuna protezione dei vecchi."""
    logits = W.T @ k
    target = logits.copy()
    target[id_su]  = logits.max() + forza
    target[id_giu] = logits.min() - forza
    delta = target - logits
    dW = np.outer(k, delta) / (k @ k + 1e-9)
    return W + dW


def edit_memit(W, K1, V1_target, K0, lam=1.0):
    """MEMIT: impone i nuovi fatti (K1->V1) proteggendo i vecchi (K0).

    W   : (D, V)   matrice di proiezione attuale
    K1  : (D, m)   chiavi dei fatti NUOVI (m fatti), in colonna
    V1_target: (V, m) output desiderato per ciascun fatto nuovo, in colonna
    K0  : (D, n)   chiavi dei fatti da PRESERVARE, in colonna
    lam : regolarizzazione (e ammorbidisce l'inverso)

    Ritorna W aggiornata.
    """
    D = W.shape[0]
    C = K0 @ K0.T + lam * np.eye(D)      # covarianza dei fatti da proteggere
    # residuo da imporre sui nuovi fatti: quanto l'output attuale e' lontano
    R = V1_target - (W.T @ K1)            # (V, m)
    # ΔWᵀ = R · K1ᵀ · (C + K1 K1ᵀ)^(-1)
    M = C + K1 @ K1.T                     # (D, D)
    dWt = R @ K1.T @ np.linalg.inv(M)     # (V, D)
    return W + dWt.T                      # (D, V)


def predici_da_W(m, W_custom, parole, k=3):
    """Predizione usando una W alternativa (per testare un edit senza
    sovrascrivere il modello)."""
    ids = m._ctx_ids(parole)
    ctx, _ = m.contesto(np.array([ids]))
    from comune import softmax
    probs = softmax(ctx[0] @ W_custom)
    top = np.argsort(probs)[::-1][:k]
    return [(m.vocab.id2tok[j], round(float(probs[j]), 2)) for j in top]


if __name__ == "__main__":
    np.random.seed(0)
    vocab = Vocabolario(FRASI)
    C = 4
    m = ModelloAttention(vocab, C=C, D=16)
    X, Y = costruisci_esempi(FRASI, vocab, C)
    print("--- TRAINING DEL MODELLO BASE ---")
    m.train(X, Y, verbose=True)

    # aggiungiamo il token nuovo 'schiavo'
    vocab.lista.append("schiavo")
    vocab.tok2id["schiavo"] = len(vocab.lista) - 1
    vocab.id2tok[len(vocab.lista) - 1] = "schiavo"
    vocab.V += 1
    m.E = np.vstack([m.E, np.random.randn(1, m.D) * 0.1])
    m.W = np.hstack([m.W, np.random.randn(m.D, 1) * 0.1])
    m.V = vocab.V

    id_schiavo = vocab.tok2id["schiavo"]
    id_re = vocab.tok2id["re"]

    # chiave del fatto da editare: "dopo il"
    k_edit = m.rappresentazione(["il"])

    # contesti i cui fatti vogliamo PRESERVARE (quelli che in lezione 2.1 colavano)
    contesti_da_proteggere = [
        ["il", "principe", "diventera"],   # -> re (colava in lezione 2.1!)
        ["la"],                            # -> regina/principessa
        ["l", "uomo", "lavora", "nel"],    # -> campo
        ["il", "re", "governa", "il"],     # -> regno
    ]
    K0 = np.column_stack([m.rappresentazione(c) for c in contesti_da_proteggere])

    print("\n--- STATO INIZIALE (prima di ogni edit) ---")
    for c in [["il"]] + contesti_da_proteggere:
        print(f"  dopo {' '.join(c):26s}: {m.predici(c, 1)}")

    # ===================== lezione 2.1: rango 1, nessuna protezione =====================
    W_v4 = edit_v4_rango1(m.W.copy(), k_edit, id_schiavo, id_re, forza=8.0)

    # ===================== lezione 2.5: MEMIT con protezione ==========================
    # target per il fatto nuovo: vogliamo 'schiavo' in cima per la chiave k_edit
    logits_ora = m.W.T @ k_edit
    v_target = logits_ora.copy()
    v_target[id_schiavo] = logits_ora.max() + 8.0
    v_target[id_re]      = logits_ora.min() - 8.0
    K1 = k_edit.reshape(-1, 1)               # (D, 1) una chiave nuova
    V1 = v_target.reshape(-1, 1)             # (V, 1)
    W_memit = edit_memit(m.W.copy(), K1, V1, K0, lam=1.0)

    # ===================== confronto ==========================================
    def collaterale(W_custom):
        """Quanti dei fatti da proteggere restano corretti dopo l'edit."""
        attesi = {tuple(c): m.predici(c, 1)[0][0] for c in contesti_da_proteggere}
        ok = 0
        for c in contesti_da_proteggere:
            if predici_da_W(m, W_custom, c, 1)[0][0] == attesi[tuple(c)]:
                ok += 1
        return ok, len(contesti_da_proteggere)

    print("\n--- DOPO L'EDIT: il fatto nuovo e' stato imposto? ---")
    print(f"  lezione 2.1    dopo 'il': {predici_da_W(m, W_v4, ['il'], 1)}")
    print(f"  MEMIT dopo 'il': {predici_da_W(m, W_memit, ['il'], 1)}")

    print("\n--- COLLATERALE: fatti da proteggere ancora corretti? ---")
    ok4, tot = collaterale(W_v4)
    okm, _   = collaterale(W_memit)
    print(f"  lezione 2.1 (rango 1, nessuna protezione): {ok4}/{tot} preservati")
    print(f"  MEMIT (con protezione):           {okm}/{tot} preservati")

    print("\n--- DETTAGLIO sui fatti protetti ---")
    print(f"  {'contesto':28s} | {'lezione 2.1':>12s} | {'MEMIT':>12s}")
    for c in contesti_da_proteggere:
        p4 = predici_da_W(m, W_v4, c, 1)[0][0]
        pm = predici_da_W(m, W_memit, c, 1)[0][0]
        atteso = m.predici(c, 1)[0][0]
        nota4 = p4 if p4 == atteso else f"{p4}(!)"
        notam = pm if pm == atteso else f"{pm}(!)"
        print(f"  {' '.join(c):28s} | {nota4:>12s} | {notam:>12s}")

    print("\n  '(!)' = fatto vecchio ROTTO dall'edit. MEMIT, proteggendo")
    print("  esplicitamente le chiavi K0, ne rompe meno di lezione 2.1.")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# Prova a risolverli modificando questo file (o una copia). Le soluzioni non
# sono fornite: l'obiettivo e' sperimentare e osservare i numeri.
#
# 1. (base) Togli fatti da K0 uno alla volta: quali edit tornano a 'colare'?
# 2. (medio) Varia lambda (0.1, 1, 10): come cambia il trade-off tra imporre
#    il fatto nuovo e proteggere i vecchi?
# 3. (sfida) Fai DUE edit in sequenza con MEMIT (schiavo, poi un altro):
#    il secondo edit rompe il primo? Aggiungi la chiave del primo edit a K0
#    del secondo e riprova.
#
# ==============================================================================
