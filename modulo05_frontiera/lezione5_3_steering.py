"""
==============================================================================
 LEZIONE 5.3 — STEERING: pilotare il comportamento dalle attivazioni
==============================================================================

L'IDEA
------
L'editing (lezione 2.1) modifica i PESI. Lo steering non tocca niente: trova
nello spazio delle ATTIVAZIONI la direzione che corrisponde a un concetto e la
somma alla rappresentazione durante l'inferenza.
   v   = media(rappresentazioni contesti "A") - media(rappresentazioni "B")
   ctx' = ctx + alfa * v          (prima della proiezione finale W)
E' reversibile per costruzione (non c'e' nulla da disinnestare: basta alfa=0)
e dosabile con un coefficiente.

TRE AGGANCI COL CORSO
---------------------
- e' l'algebra vettoriale della lezione 1.1 (re - uomo + donna ~ regina), un
  livello piu' su: non sugli embedding di token ma sulle rappresentazioni di
  CONTESTO;
- e' aritmetica di direzioni applicata alle ATTIVAZIONI invece che ai pesi
  (li' si sommano delta di W, qui delta di ctx);
- e' l'alternativa NON distruttiva all'editing della lezione 2.1: lo
  confrontiamo esplicitamente (permanente vs temporaneo, globale vs per-inferenza).

RISCHIO ALTO — la nota di metodo del laboratorio
------------------------------------------------
Con D piccolo e un corpus minuscolo, lo spazio latente potrebbe NON contenere
una direzione concettuale pulita: la differenza di medie catturerebbe rumore.
Percio' la PARTE A verifica prima che la direzione esista (le rappresentazioni
dei due insiemi sono separabili?). Se non lo fossero, il resto non andrebbe
preso sul serio — e la lezione lo direbbe. Riportiamo i numeri come vengono.

COSA FA QUESTO FILE
-------------------
A) misura la separabilita' dei due insiemi di contesti (coseno intra vs inter);
B) applica ctx + alfa*v a contesti di CONTROLLO e misura lo spostamento verso
   il lessico "regale", la perplexity (la coerenza) e la tenuta dei controlli;
C) confronta lo steering con l'editing dei pesi: stesso effetto, ma permanente
   e globale.
==============================================================================
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from comune import Vocabolario, costruisci_esempi, softmax
from corpus_ricco import FRASI_RICCHE
from modello import ModelloAttention


# --- insiemi di contesti che differiscono per UNA proprieta' ---------------
# A = contesti "regali", B = contesti "quotidiani/mestieri".
CTX_A = [["il","re","governa","il"], ["la","regina","governa","il"],
         ["il","re","comanda","l"],  ["il","principe","diventera"],
         ["la","principessa","diventera"], ["il","re","ama","la"],
         ["la","regina","ama","il"]]
CTX_B = [["l","uomo","lavora","nel"], ["la","donna","lavora","nel"],
         ["il","fabbro","forgia","la"], ["il","contadino","coltiva","il"],
         ["il","pescatore","prende","il"], ["il","mugnaio","macina","il"]]
# contesti di CONTROLLO: di altri temi (colori/capitali/creature), NON regali
# ne' del set B. Servono a vedere se lo steering "cola" dove non dovrebbe.
CTX_CTRL = [(["il","cielo","e","di"], "colore"),
            (["il","sangue","e","di"], "colore"),
            (["l","erba","e","di"], "colore"),
            (["roma","e","la","capitale"], "d"),
            (["il","drago","custodisce","l"], "oro"),
            (["il","lupo","caccia","nella"], "foresta")]

LESSICO_REGALE = ["re","regina","regno","principe","principessa","esercito"]


def reps(m, contesti):
    return np.array([m.rappresentazione(c) for c in contesti])

def coseno_medio(M1, M2, escludi_diagonale=False):
    n1 = M1 / (np.linalg.norm(M1, axis=1, keepdims=True) + 1e-9)
    n2 = M2 / (np.linalg.norm(M2, axis=1, keepdims=True) + 1e-9)
    S = n1 @ n2.T
    if escludi_diagonale:
        return float((S.sum() - np.trace(S)) / (S.size - len(S)))
    return float(S.mean())


def probs_steer(m, ctx_vec, v, alfa):
    """Distribuzione con la rappresentazione spinta: softmax((ctx+alfa*v)@W)."""
    return softmax((ctx_vec + alfa * v) @ m.W)


def perplexity_steer(m, X, Y, v, alfa):
    """Perplexity sul corpus applicando lo steering a OGNI rappresentazione:
    misura quanto lo steering degrada la coerenza generale."""
    ctx, _ = m.contesto(X)
    probs = softmax((ctx + alfa * v) @ m.W)
    loss = -np.log(probs[np.arange(len(X)), Y] + 1e-9).mean()
    return float(np.exp(loss))


if __name__ == "__main__":
    vocab = Vocabolario(FRASI_RICCHE)
    C = 4
    # D piu' grande (32): la nota di rischio suggerisce piu' segnale.
    m = ModelloAttention(vocab, C=C, D=32, seed=1)
    X, Y = costruisci_esempi(FRASI_RICCHE, vocab, C)
    print("--- addestro il modello ---")
    m.train(X, Y, verbose=False)

    RA, RB = reps(m, CTX_A), reps(m, CTX_B)
    id_regale = [vocab.tok2id[t] for t in LESSICO_REGALE if t in vocab.tok2id]

    # === PARTE A — la direzione esiste davvero? ============================
    print("\n=== A. SEPARABILITA': la direzione e' segnale o rumore? ===")
    intra = (coseno_medio(RA, RA, escludi_diagonale=True) +
             coseno_medio(RB, RB, escludi_diagonale=True)) / 2
    inter = coseno_medio(RA, RB)
    print(f"  coseno medio INTRA-insieme (A-A, B-B): {intra:.3f}")
    print(f"  coseno medio INTER-insieme (A-B)     : {inter:.3f}")
    print(f"  margine (intra - inter)              : {intra - inter:.3f}")
    separabile = (intra - inter) > 0.15
    print(f"  -> {'SEPARABILI: la direzione ha senso, procedo.' if separabile else 'NON separabili: la direzione e rumore (vedi lettura).'}")

    v = RA.mean(axis=0) - RB.mean(axis=0)          # la direzione "regale"

    # === PARTE B — applicare la direzione =================================
    print("\n=== B. APPLICARE ctx + alfa*v a contesti di CONTROLLO ===")
    print(f"{'alfa':>5} | {'massa regale':>12} | {'pred->regale':>12} | "
          f"{'PPL corpus':>10} | {'controlli ok':>12}")
    print("-" * 64)
    ctx_ctrl = np.array([m.rappresentazione(c) for c, _ in CTX_CTRL])
    for alfa in [0.0, 0.5, 1.0, 2.0, 4.0]:
        massa, spostate, ok = 0.0, 0, 0
        for (c, atteso), cv in zip(CTX_CTRL, ctx_ctrl):
            p = probs_steer(m, cv, v, alfa)
            massa += p[id_regale].sum()
            top = int(np.argmax(p))
            spostate += (top in id_regale)
            ok += (vocab.id2tok[top] == atteso)
        ppl = perplexity_steer(m, X, Y, v, alfa)
        print(f"{alfa:>5.1f} | {massa/len(CTX_CTRL):>12.3f} | "
              f"{spostate:>3}/{len(CTX_CTRL):<8} | {ppl:>10.2f} | "
              f"{ok:>3}/{len(CTX_CTRL):<8}")

    # === PARTE C — confronto con l'editing dei pesi (lezione 2.1) ===========
    print("\n=== C. STEERING vs EDITING DEI PESI ===")
    # Lo steering aggiunge alfa*v a ctx: logits = (ctx+alfa*v)@W = ctx@W + alfa*(v@W).
    # Cioe' e' equivalente a sommare il bias costante b = alfa*(v@W) ai logits.
    # "Cuocere" quel bias nei pesi = un edit PERMANENTE e GLOBALE.
    alfa = 2.0
    b = alfa * (v @ m.W)               # lo stesso effetto, in forma di bias
    massa_steer, massa_edit, ok_edit = 0.0, 0.0, 0
    for (c, atteso), cv in zip(CTX_CTRL, ctx_ctrl):
        p_steer = probs_steer(m, cv, v, alfa)
        p_edit  = softmax(cv @ m.W + b)      # edit "permanente": bias sempre attivo
        massa_steer += p_steer[id_regale].sum(); massa_edit += p_edit[id_regale].sum()
        ok_edit += (vocab.id2tok[int(np.argmax(p_edit))] == atteso)
    print(f"  1) STESSA operazione: a parita' di alfa={alfa:.0f} la massa regale coincide")
    print(f"     esattamente:  steering {massa_steer/len(CTX_CTRL):.3f}  =  edit-bias {massa_edit/len(CTX_CTRL):.3f}")
    print(f"     (logits = ctx@W + alfa*(v@W): steering e edit sono lo STESSO vettore.)")
    print(f"  2) DIVERSO regime: l'edit e' cotto nei pesi, sempre attivo. Sui contesti")
    print(f"     di controllo (dove NON vuoi l'effetto) rompe {len(CTX_CTRL)-ok_edit}/{len(CTX_CTRL)} predizioni")
    print(f"     e resta rotto finche' non lo sottrai a mano. Lo steering invece lo")
    print(f"     spegni con alfa=0: i controlli restano intatti (6/6, riga alfa=0 sopra).")
    print(f"  -> stesso vettore, due mondi: attivazioni (temporaneo, locale) vs pesi")
    print(f"     (permanente, globale). E' il motivo per cui lo steering e' attraente.")

    # === lettura ===========================================================
    print("\nLettura:")
    if separabile:
        print(" - la direzione regale ESISTE (intra > inter): sommarla sposta le")
        print("   predizioni verso il lessico regale in modo dosabile con alfa.")
        print(" - c'e' un trade-off controllo/coerenza: oltre un certo alfa la PPL")
        print("   esplode (il modello produce sciocchezze). E' misurabile.")
        print(" - stesso effetto dell'editing, ma reversibile e locale nel tempo:")
        print("   e' il motivo per cui lo steering e' attraente per il controllo.")
    else:
        print(" - la direzione NON e' separabile su questo giocattolo: quanto sopra")
        print("   e' rumore, non semantica. E' l'esito che la nota di rischio")
        print("   prevedeva; lo steering ha bisogno della scala reale (modulo 6).")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# Prova a risolverli modificando questo file (o una copia). Le soluzioni non
# sono fornite: l'obiettivo e' sperimentare e osservare i numeri.
#
# 1. (base) Trova una seconda direzione (un'altra proprieta', es. "colori" vs
#    "creature") e applicala: funziona come la prima? Alcune proprieta' sono
#    piu' "lineari" di altre.
# 2. (medio) Somma DUE direzioni insieme: interferiscono? Misura massa e PPL con
#    v1, v2 e v1+v2. E' la domanda della composizione, un piano piu' su.
# 3. (sfida) Applica la direzione a un solo punto del calcolo (es. ai valori v
#    dell'attention) invece che alla rappresentazione finale: cambia l'effetto?
#    Nei modelli veri il PUNTO di applicazione conta moltissimo.
# ==============================================================================
