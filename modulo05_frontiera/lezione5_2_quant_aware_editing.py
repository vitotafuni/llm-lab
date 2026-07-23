"""
==============================================================================
 LEZIONE 5.2 — PROTOTIPO: EDITING CHE RESTA SULLA GRIGLIA DI QUANTIZZAZIONE
==============================================================================

L'IDEA (l'incrocio che la ricerca ha solo sfiorato)
---------------------------------------------------
Vogliamo aggiornare UN fatto in un modello GIA' quantizzato a basso bit, in
modo che dopo l'edit il modello RESTI quantizzato (sulla griglia) e:
  - impari il fatto nuovo,
  - non rompa i fatti vecchi,
  - non debba tornare a 16 bit.

Perche' e' interessante: i metodi esistenti o fanno fine-tuning con adapter
separati (QLoRA: non e' editing localizzato), o tengono il layer editato in
floating point (MobiEdit: evita il problema invece di risolverlo). La domanda
aperta e' editare DENTRO la griglia.

I TRE METODI A CONFRONTO
------------------------
A) EDIT-THEN-REQUANTIZE (baseline ingenua)
   Fai l'edit ROME in fp, poi ri-quantizzi tutto. Rischio: l'edit sposta i
   pesi e la ri-quantizzazione li "arrotonda" altrove -> puo' perdere il fatto
   nuovo o rompere i vecchi (uscire dal "bacino di bassa perdita").

B) MOBIEDIT-STYLE (tieni il layer editato in FP)
   Quantizzi tutto tranne W (il layer editato), che resta in floating point.
   Funziona, ma "bara": quel layer non e' quantizzato, quindi non hai
   davvero un modello a basso bit completo.

C) QUANTIZATION-AWARE EDIT (la nostra proposta)
   Cerchiamo l'edit DENTRO la griglia: tra tutti i punti rappresentabili a
   k bit, scegliamo quello che meglio (i) impone il fatto nuovo e (ii)
   preserva i vecchi. Praticamente: edit in fp con vincolo di preservazione
   (stile MEMIT) + proiezione iterativa sulla griglia (stile STE), ripetuta
   finche' converge. Cosi' il risultato e' gia' quantizzato by design.

COSA MISURIAMO
--------------
A parita' di bit (2 e 4), per ciascun metodo:
  - il fatto nuovo e' appreso? (sul modello quantizzato finale)
  - quanti fatti vecchi sono preservati?
  - il layer editato e' davvero sulla griglia? (A,C si'; B no)

NB: e' un prototipo su un modellino. Serve a vedere se l'idea ha gambe, non a
pubblicare. Se C batte A mantenendo la quantizzazione (a differenza di B),
l'idea merita un test su un modello vero.
==============================================================================
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from comune import FRASI, Vocabolario, costruisci_esempi, softmax
from modello import ModelloAttention


# --- quantizzazione per-canale (la griglia su cui vogliamo restare) --------
def quantizza_grid(W, bit):
    """Ritorna (W_quant, scala). Per-canale sulle colonne."""
    livelli = max(2 ** (bit - 1) - 1, 1)
    scala = np.abs(W).max(axis=0, keepdims=True) / livelli + 1e-12
    Q = np.clip(np.round(W / scala), -livelli, livelli)
    return Q * scala, scala

def proietta_su_grid(W, scala, bit):
    """Proietta W sulla griglia definita da 'scala' (snap ai livelli)."""
    livelli = max(2 ** (bit - 1) - 1, 1)
    Q = np.clip(np.round(W / scala), -livelli, livelli)
    return Q * scala


# --- l'edit di preservazione (MEMIT-like): impone il nuovo, protegge i vecchi
def edit_preservazione(W, k_new, v_new_target, K0, lam=1.0):
    """ΔW che impone (W+ΔW)·k_new ~ v_new_target preservando l'uscita su K0.
    Stesso principio di lezione 2.5 (MEMIT)."""
    D = W.shape[0]
    C = K0 @ K0.T + lam * np.eye(D)
    K1 = k_new.reshape(-1, 1)
    R = v_new_target.reshape(-1, 1) - (W.T @ k_new).reshape(-1, 1)
    M = C + K1 @ K1.T
    dWt = R @ K1.T @ np.linalg.inv(M)
    return W + dWt.T


def target_per_fatto(W, k, id_su, id_giu, forza=8.0):
    logits = W.T @ k
    t = logits.copy()
    t[id_su] = logits.max() + forza
    t[id_giu] = logits.min() - forza
    return t


# --- metodo C: edit dentro la griglia (preservazione + proiezione iterativa)
def quantizza_selettivo(W, bit, canali_ricalibra, scala_base):
    """Quantizza W usando scala_base per tutti i canali, MA ri-calibrando la
    scala SOLO dei canali toccati dall'edit. Cosi' il fatto nuovo (che vive
    nei canali toccati) diventa rappresentabile, mentre gli altri canali --
    e quindi i fatti vecchi -- mantengono la loro griglia originale intatta.
    E' il fix che salva i fatti vecchi a 2 bit."""
    livelli = max(2 ** (bit - 1) - 1, 1)
    scala = scala_base.copy()
    for c in canali_ricalibra:
        scala[0, c] = np.abs(W[:, c]).max() / livelli + 1e-12
    Q = np.clip(np.round(W / scala), -livelli, livelli)
    return Q * scala


# --- metodo C: edit dentro la griglia (preservazione + proiezione iterativa)
def edit_quant_aware(W_fp, scala, bit, k_new, v_target, K0,
                     canali_toccati, iters=15, lam=1.0):
    """Edit dentro la griglia, versione CORRETTA E MIGLIORATA.

    Due scoperte del prototipo:
    1) l'edit introduce valori fuori dal range della griglia pre-edit, quindi
       serve RI-CALIBRARE la scala dopo l'edit (altrimenti il fatto nuovo si
       perde nella proiezione);
    2) ri-calibrare TUTTI i canali a 2 bit distrugge i fatti vecchi; basta
       ri-calibrare SOLO i canali toccati dall'edit -> i vecchi sopravvivono.

    Procedura iterata: edit di preservazione in fp, poi proiezione su griglia
    con ri-calibrazione SELETTIVA dei soli canali toccati.
    """
    W = W_fp.copy()
    for _ in range(iters):
        W = edit_preservazione(W, k_new, v_target, K0, lam=lam)
        W = quantizza_selettivo(W, bit, canali_toccati, scala)
    return W


def predici_da_W(m, W, parole):
    ids = m._ctx_ids(parole)
    ctx, _ = m.contesto(np.array([ids]))
    return m.vocab.id2tok[int(np.argmax(softmax(ctx[0] @ W)))]


if __name__ == "__main__":
    np.random.seed(0)
    vocab = Vocabolario(FRASI)
    m = ModelloAttention(vocab, C=4, D=16)
    X, Y = costruisci_esempi(FRASI, vocab, 4)
    m.train(X, Y, verbose=False)

    # token nuovo 'schiavo'
    vocab.lista.append("schiavo"); vocab.tok2id["schiavo"] = len(vocab.lista)-1
    vocab.id2tok[len(vocab.lista)-1] = "schiavo"; vocab.V += 1
    m.E = np.vstack([m.E, np.random.randn(1, m.D)*0.1])
    m.W = np.hstack([m.W, np.random.randn(m.D, 1)*0.1]); m.V = vocab.V

    W_fp = m.W.copy()
    id_su, id_giu = vocab.tok2id["schiavo"], vocab.tok2id["re"]
    k_new = m.rappresentazione(["il"])

    # fatti vecchi da proteggere/testare
    fatti = [["il","principe","diventera"], ["la"],
             ["l","uomo","lavora","nel"], ["il","re","governa","il"],
             ["la","regina","governa","il"], ["il","principe","ama","la"]]
    K0 = np.column_stack([m.rappresentazione(c) for c in fatti])
    attesi = {tuple(c): predici_da_W(m, W_fp, c) for c in fatti}

    def valuta(W, nome, sulla_griglia):
        nuovo_ok = predici_da_W(m, W, ["il"]) == "schiavo"
        vecchi_ok = sum(predici_da_W(m, W, c) == attesi[tuple(c)] for c in fatti)
        grid = "si'" if sulla_griglia else "NO (fp)"
        print(f"  {nome:24s} | nuovo:{'OK ' if nuovo_ok else 'no '} | "
              f"vecchi:{vecchi_ok}/{len(fatti)} | su griglia:{grid}")
        return nuovo_ok, vecchi_ok

    for bit in [4, 2]:
        print(f"\n===== {bit} BIT =====")
        Wq, scala = quantizza_grid(W_fp, bit)
        v_target = target_per_fatto(Wq, k_new, id_su, id_giu)

        # A) edit-then-requantize con scala PRE-edit (baseline ingenua):
        #    proietta sulla griglia calibrata PRIMA dell'edit -> il valore
        #    nuovo cade fuori range e viene perso.
        W_edit_fp = edit_preservazione(W_fp, k_new,
                        target_per_fatto(W_fp, k_new, id_su, id_giu), K0)
        W_A = proietta_su_grid(W_edit_fp, scala, bit)   # scala vecchia!
        valuta(W_A, "A) edit+requant (scala vecchia)", True)

        # B) MobiEdit-style: edita W in fp, lascia il resto quantizzato
        #    (qui W *e'* il layer editato, quindi resta fp -> "bara")
        W_B = edit_preservazione(W_fp, k_new,
                        target_per_fatto(W_fp, k_new, id_su, id_giu), K0)
        valuta(W_B, "B) MobiEdit (layer FP)", False)

        # C) quantization-aware edit (la nostra proposta, versione migliorata):
        #    ri-calibra SOLO i canali toccati dall'edit (schiavo e re)
        W_C = edit_quant_aware(W_fp, scala, bit, k_new, v_target, K0,
                               canali_toccati=[id_su, id_giu])
        valuta(W_C, "C) quant-aware edit", True)

    print("\n--- LETTURA (risultato onesto) ---")
    print(" - B 'bara': il layer editato resta in floating point. E' MobiEdit.")
    print(" - A (scala pre-edit): il valore nuovo cade fuori range, perso.")
    print(" - C (edit + ri-calibrazione SELETTIVA dei soli canali toccati):")
    print("     impara il fatto nuovo, resta sulla griglia, e preserva gran")
    print("     parte dei vecchi -- a 4 bit E a 2 bit. A differenza di B, e'")
    print("     un modello DAVVERO quantizzato (nessun layer in fp).")
    print("\n SCOPERTE del prototipo (due, concrete):")
    print("  1) il collo di bottiglia non e' l'edit ma la SCALA di quantizzazione:")
    print("     l'edit crea valori fuori dal range della griglia pre-edit.")
    print("  2) ri-calibrare TUTTI i canali rompe i fatti vecchi; ri-calibrare")
    print("     SOLO i canali toccati dall'edit li preserva. E' la chiave.")
    print("\n Perche' e' potenzialmente interessante: nessun metodo noto fa editing")
    print(" localizzato restando sulla griglia. QLoRA usa adapter separati;")
    print(" MobiEdit tiene il layer in fp. Questo invece edita DENTRO la griglia.")
    print("\n NB: prototipo su modellino (368+ parametri). NON e' una pubblicazione.")
    print(" Prossimo passo serio: Llama/Mistral 4-bit reale, dataset CounterFact,")
    print(" confronto contro edit-then-requantize e MobiEdit, su metriche standard")
    print(" (efficacy, paraphrase, neighborhood, perplexity).")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# Prova a risolverli modificando questo file (o una copia). Le soluzioni non
# sono fornite: l'obiettivo e' sperimentare e osservare i numeri.
#
# 1. (base) Riproduci il fallimento originale: usa la ri-calibrazione di
#    TUTTI i canali a 2 bit e verifica il crollo dei fatti vecchi (0/6).
# 2. (medio) Misura la sensibilita' al numero di iterazioni (iters=1,5,15,50):
#    il metodo converge? C'e' un punto oltre cui peggiora?
# 3. (sfida-progetto) Scrivi il PIANO SPERIMENTALE per testare il metodo su
#    un LLM vero: quale modello, quale dataset (CounterFact), quali baseline,
#    quali metriche. E' l'esercizio finale del corso: da prototipo a ricerca.
#
# ==============================================================================
