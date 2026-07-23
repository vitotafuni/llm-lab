"""
==============================================================================
 LEZIONE 2.8 — EMBEDDINGS: dal modello che predice al modello che rappresenta
==============================================================================

DUE SIGNIFICATI DI 'EMBEDDING'
------------------------------
Dalla lezione 1.1 usiamo gli embedding INTERNI: le righe di E, un vettore per
token. Ma "embedding" nel mondo reale significa spesso un'altra cosa:
l'embedding COME PRODOTTO — un testo intero (una frase, un documento) ridotto
a UN vettore che ne cattura il significato. E' la base della ricerca
semantica, del clustering e del RAG. Il corso lo cita ovunque e non lo ha mai
costruito. Questa lezione lo costruisce e chiude il cerchio del RAG.

La lezione 2.3 (memoria esterna) usa gia' la rappresentazione di contesto come
chiave, ma non si e' mai chiesta: *e' una buona rappresentazione?* Qui la
domanda ha una risposta misurabile.

TRE DOMANDE
-----------
1) Come si passa da N token a UN vettore? -> POOLING (media degli embedding,
   media delle rappresentazioni di contesto, ultima posizione).
2) Come si misura la vicinanza? -> COSENO (l'angolo), non la distanza
   euclidea: al coseno interessa la DIREZIONE, non la lunghezza del vettore.
3) Perche' gli embedding "grezzi" di un LM sono mediocri per la ricerca, e
   cosa li migliora -> l'ANISOTROPIA (tutti i vettori puntano quasi nella
   stessa direzione) e il TRAINING CONTRASTIVO che apre lo spazio
   (il principio di SimCSE / sentence-transformers).

COSA FA QUESTO FILE
-------------------
Costruisce un set di valutazione a GRUPPI (frasi dello stesso gruppo parlano
della stessa cosa). Poi:
 A) confronta tre strategie di pooling per retrieval;
 B) misura l'anisotropia e mostra che centrare (togliere la media) aiuta;
 C) addestra UNA matrice di proiezione P con obiettivo contrastivo (InfoNCE) e
    misura il guadagno;
 D) rifa' il recupero in stile lezione 2.3 con gli embedding migliorati:
    la qualita' del RAG E' la qualita' dell'embedding.
==============================================================================
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from comune import Vocabolario, costruisci_esempi
from corpus_ricco import FRASI_RICCHE
from modello import ModelloAttention


# --- set di valutazione: frasi RAGGRUPPATE per significato -------------------
# ogni gruppo parla della stessa cosa con parole (in parte) diverse; i gruppi
# sono semanticamente distinti. Tutti i token compaiono nel corpus di training.
GRUPPI = {
    "potere":      ["il re governa il regno", "la regina governa il regno",
                    "il re comanda l esercito", "la regina comanda l esercito"],
    "amore":       ["il re ama la regina", "la regina ama il re",
                    "il principe ama la principessa", "la principessa ama il principe"],
    "mestieri":    ["il fabbro forgia la spada", "il contadino coltiva il grano",
                    "il pescatore prende il pesce", "il mugnaio macina il grano"],
    "capitali":    ["roma e la capitale d italia", "la capitale d italia e roma",
                    "parigi e la capitale di francia", "la capitale di francia e parigi"],
    "creature":    ["il drago custodisce l oro", "il drago vola sopra la montagna",
                    "il lupo caccia nella foresta", "il lupo ulula alla luna"],
    "colori":      ["il cielo e di colore azzurro", "il sangue e di colore rosso",
                    "l erba e di colore verde", "il sole e di colore giallo"],
}
FRASI_EVAL = [f for g in GRUPPI.values() for f in g]
LABEL = [g for g, frasi in GRUPPI.items() for _ in frasi]


# --- pooling: da N token a UN vettore ---------------------------------------
def emb_media_token(m, frase):
    """Media delle righe di E dei token: ignora contesto e ordine."""
    ids = m.vocab.codifica(frase.split())
    return m.E[ids].mean(axis=0)


def emb_media_ctx(m, frase):
    """Media delle rappresentazioni di contesto su ogni posizione: usa
    l'attention, quindi contesto e ordine."""
    parole = frase.split()
    reps = [m.rappresentazione(parole[:i + 1]) for i in range(len(parole))]
    return np.mean(reps, axis=0)


def emb_ultima(m, frase):
    """Solo la rappresentazione dell'ultima posizione."""
    return m.rappresentazione(frase.split())


# --- similarita' coseno e retrieval -----------------------------------------
def normalizza(M):
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)

def coseno_matrice(M):
    Mn = normalizza(M)
    return Mn @ Mn.T

def retrieval_top1(M, label):
    """Per ogni frase, la piu' simile (coseno, esclusa se stessa) e' dello
    stesso gruppo? Ritorna l'accuratezza top-1."""
    S = coseno_matrice(M)
    np.fill_diagonal(S, -np.inf)
    vicino = np.argmax(S, axis=1)
    ok = sum(label[i] == label[vicino[i]] for i in range(len(label)))
    return ok / len(label)

def coseno_medio_casuale(M):
    """Coseno medio tra coppie diverse: se ~1 lo spazio e' anisotropo
    (schiacciato in un cono), e le distanze discriminano poco."""
    S = coseno_matrice(M)
    n = len(M)
    return float((S.sum() - np.trace(S)) / (n * n - n))


def matrice_embedding(m, frasi, pooling):
    return np.array([pooling(m, f) for f in frasi])


# --- proiezione contrastiva (InfoNCE) ---------------------------------------
def perdita_infonce(P, A, label, tau=0.1):
    """A (n,D) embedding di base -> Z = A@P proiettati e normalizzati.
    InfoNCE supervisionato: per ogni ancora, i positivi sono le frasi dello
    STESSO gruppo, i negativi tutte le altre del batch.
        L = -log( sum_{p in pos} exp(sim(a,p)/tau) / sum_{j != a} exp(sim(a,j)/tau) )
    Struttura identica alla cross-entropy del repo, applicata alle SIMILARITA'
    invece che ai logits."""
    Z = normalizza(A @ P)
    S = (Z @ Z.T) / tau
    n = len(A)
    lab = np.array(label)
    pos = (lab[:, None] == lab[None, :]) & ~np.eye(n, dtype=bool)
    valid = ~np.eye(n, dtype=bool)
    S = np.where(valid, S, -np.inf)
    logden = np.log(np.exp(S).sum(axis=1) + 1e-12)          # denom: tutti i j!=a
    Snum = np.where(pos, S, -np.inf)
    lognum = np.log(np.exp(Snum).sum(axis=1) + 1e-12)       # num: solo positivi
    return float(-(lognum - logden).mean())


def addestra_proiezione(A, label, tau=0.1, passi=120, lr=0.5, eps=1e-4, seed=0):
    """Gradiente NUMERICO su P (scelta didattica dichiarata: P e' piccola,
    D x D valori, e il gradiente numerico e' semplice e robusto). Parte da
    P = identita' (proiezione neutra) e la migliora a discesa."""
    D = A.shape[1]
    P = np.eye(D)
    L_iniziale = perdita_infonce(P, A, label, tau)   # loss con P = identita'
    for _ in range(passi):
        G = np.zeros_like(P)
        base = perdita_infonce(P, A, label, tau)
        for i in range(D):
            for j in range(D):
                P[i, j] += eps
                G[i, j] = (perdita_infonce(P, A, label, tau) - base) / eps
                P[i, j] -= eps
        P -= lr * G
    return P, L_iniziale


if __name__ == "__main__":
    vocab = Vocabolario(FRASI_RICCHE)
    C = 4
    m = ModelloAttention(vocab, C=C, D=16, seed=1)
    X, Y = costruisci_esempi(FRASI_RICCHE, vocab, C)
    print("--- addestro il modello di base (poi lo usiamo come 'encoder') ---")
    m.train(X, Y, verbose=False)

    # === PARTE A — pooling a confronto =====================================
    print("\n=== A. POOLING: quale strategia rappresenta meglio la frase? ===")
    print(f"{'strategia':>16} | {'retrieval top-1':>15}")
    print("-" * 36)
    poolings = {"media_token": emb_media_token,
                "media_ctx":   emb_media_ctx,
                "ultima":      emb_ultima}
    embs = {}
    for nome, fn in poolings.items():
        M = matrice_embedding(m, FRASI_EVAL, fn)
        embs[nome] = M
        print(f"{nome:>16} | {retrieval_top1(M, LABEL):>15.2%}")

    # === PARTE B — anisotropia e centering =================================
    print("\n=== B. ANISOTROPIA: lo spazio e' schiacciato? ===")
    base_pool = "media_token"
    M = embs[base_pool]
    print(f"(base: pooling '{base_pool}')")
    print(f"  coseno medio tra coppie casuali (grezzo): {coseno_medio_casuale(M):.3f}")
    Mc = M - M.mean(axis=0, keepdims=True)         # centering: togli la media
    print(f"  coseno medio dopo centering             : {coseno_medio_casuale(Mc):.3f}")
    print(f"  retrieval grezzo   : {retrieval_top1(M, LABEL):.2%}")
    print(f"  retrieval centrato : {retrieval_top1(Mc, LABEL):.2%}")
    print("  Lettura: il coseno casuale grezzo e' positivo -> i vettori puntano")
    print("  un po' tutti nella stessa direzione (una media comune). Sul")
    print("  giocattolo l'effetto e' lieve; nei LM veri e' severo (coseno > 0.8).")
    print("  Gia' cosi', togliere la media (centering) apre lo spazio e alza il")
    print("  retrieval: e' il trucco piu' economico prima di addestrare qualsiasi cosa.")

    # === PARTE C — proiezione contrastiva ==================================
    print("\n=== C. PROIEZIONE CONTRASTIVA (InfoNCE): avvicina simili, allontana diversi ===")
    print(f"(base: pooling '{base_pool}', P parte dall'identita')")
    P, L0 = addestra_proiezione(M, LABEL, tau=0.1, passi=120, lr=0.5)
    Mp = M @ P
    L1 = perdita_infonce(P, M, LABEL, tau=0.1)
    print(f"  loss InfoNCE:  inizio {L0:.3f}  ->  fine {L1:.3f}")
    print(f"  coseno medio casuale:  prima {coseno_medio_casuale(M):.3f}  ->  dopo {coseno_medio_casuale(Mp):.3f}")
    print(f"  retrieval top-1:       prima {retrieval_top1(M, LABEL):.2%}  ->  dopo {retrieval_top1(Mp, LABEL):.2%}")

    # === PARTE D — l'aggancio al RAG (lezione 2.3) ==========================
    print("\n=== D. RAG: la stessa memoria esterna, con embedding migliori ===")
    print("La lezione 2.3 usava la rappresentazione di contesto GREZZA come")
    print("chiave. La qualita' del recupero E' la qualita' dell'embedding:")
    print(f"  memoria con chiavi grezze     : retrieval {retrieval_top1(M, LABEL):.2%}")
    print(f"  memoria con chiavi proiettate : retrieval {retrieval_top1(Mp, LABEL):.2%}")
    print("  -> migliorare l'embedding migliora il RAG senza toccare i pesi.")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# Prova a risolverli modificando questo file (o una copia). Le soluzioni non
# sono fornite: l'obiettivo e' sperimentare e osservare i numeri.
#
# 1. (base) Nel pooling 'media_token' escludi le stopword (il, la, e, di, l,
#    un, una, nel, nella, sopra, alla): il retrieval migliora? Perche' le
#    parole-funzione 'diluiscono' il significato?
# 2. (medio) Varia la temperatura tau (0.01, 0.1, 1.0) nell'InfoNCE: come cambia
#    la separazione tra gruppi? Traccia il coseno medio intra-gruppo vs
#    inter-gruppo dopo la proiezione.
# 3. (sfida) Costruisci un caso in cui il coseno inganna: due frasi con parole
#    quasi identiche ma significato opposto (una negazione). L'embedding le
#    distingue? E' un limite noto della ricerca semantica — e il motivo per cui
#    a volte il RAG recupera il documento sbagliato.
# ==============================================================================
