"""
==============================================================================
 LEZIONE 2.7 — AGGIUNGERE TOKEN NUOVI A UN MODELLO GIA' ADDESTRATO
==============================================================================

IL PROBLEMA REALE
-----------------
Finora abbiamo barato: il vocabolario conosceva GIA' tutti i token, anche
quelli "futuri". Nel mondo vero parti da un modello completo e arriva una
parola MAI vista (un nome proprio, un termine tecnico, un simbolo nuovo).
Come la incorpori senza riaddestrare da zero?

DUE SCENARI DA NON CONFONDERE
-----------------------------
SCENARIO A — la parola e' nuova ma fatta di PEZZI noti.
   I modelli reali usano tokenizzatori a SOTTOPAROLE (BPE): "Lisbona" diventa
   ["Lis","bona"], pezzi gia' nel vocabolario. Spesso NON serve aggiungere
   nulla: il vocabolario e' chiuso ma copre infinite parole ricombinando pezzi.
   E' perche' un LLM puo' scrivere parole inventate senza mai "imparare" un
   nuovo token.

SCENARIO B — vuoi davvero un TOKEN DEDICATO nuovo.
   Token speciali (<|tag|>), termini di dominio frequenti che non vuoi
   spezzare, simboli nuovi. Qui devi ESPANDERE due matrici:
     - E (embedding in ingresso): aggiungi una RIGA  -> la rappresentazione.
     - W (proiezione in uscita) : aggiungi una COLONNA -> il punteggio del
       token come possibile "successivo".

IL PUNTO DELICATO: COME INIZIALIZZARE LA RIGA NUOVA
--------------------------------------------------
Se dai al token nuovo un embedding CASUALE, nasce "ignorante": il training
deve partire da zero e il modello nel frattempo lo tratta a caso.
Trucco standard e molto efficace: inizializzarlo come la MEDIA degli
embedding di token gia' noti e semanticamente vicini (es. i suoi sottopezzi,
o sinonimi). Cosi' il token nuovo NASCE GIA' SAPENDO qualcosa e il training
parte da una base sensata. E' esattamente cio' che si fa quando si aggiungono
token a un modello pre-addestrato (es. mean-initialization degli embedding).

COSA MISURIAMO
--------------
Aggiungiamo il token "sovrano" (sinonimo di re/regina) e gli insegnamo
"il sovrano governa il regno". Confrontiamo:
   - init CASUALE  vs  init INTELLIGENTE (media di re,regina,principe)
Guardiamo quanti passi servono per imparare il fatto nuovo e quanto e'
sensata la rappresentazione iniziale (vicinanza ai sinonimi).

NOTA SULLA PROIEZIONE DI USCITA W
---------------------------------
Anche la nuova COLONNA di W va inizializzata. Una scelta sensata e' la media
delle colonne dei token vicini: cosi' il modello sa gia' "dove" collocare il
nuovo token nello spazio delle uscite.
==============================================================================
"""
import numpy as np
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from comune import Vocabolario, costruisci_esempi
from modello import ModelloAttention


# corpus base (senza il token nuovo "sovrano")
FRASI_BASE = [
    "il re governa il regno", "la regina governa il regno",
    "il principe diventera re", "la principessa diventera regina",
    "il re ama la regina", "la regina ama il re",
    "il re comanda l esercito", "la regina comanda l esercito",
    "il principe ama la principessa", "la principessa ama il principe",
]


def espandi_per_token_nuovo(m, vocab, nuovo, init="intelligente", vicini=None):
    """Aggiunge UN token al vocabolario e espande E (riga) e W (colonna).

    init = "casuale"      -> riga/colonna random (il token nasce ignorante)
    init = "intelligente" -> media degli embedding/colonne dei 'vicini'
                             (il token nasce gia' simile a parole note).
    Ritorna l'id del nuovo token.
    """
    # 1) registra il token nel vocabolario
    if nuovo in vocab.tok2id:
        return vocab.tok2id[nuovo]
    nuovo_id = len(vocab.lista)
    vocab.lista.append(nuovo)
    vocab.tok2id[nuovo] = nuovo_id
    vocab.id2tok[nuovo_id] = nuovo
    vocab.V += 1

    # 2) prepara riga di E e colonna di W
    if init == "casuale" or not vicini:
        nuova_riga = np.random.randn(1, m.D) * 0.1
        nuova_col  = np.random.randn(m.D, 1) * 0.1
    else:
        idx = [vocab.tok2id[v] for v in vicini]
        nuova_riga = m.E[idx].mean(axis=0, keepdims=True)      # media embedding
        nuova_col  = m.W[:, idx].mean(axis=1, keepdims=True)   # media colonne out

    m.E = np.vstack([m.E, nuova_riga])
    m.W = np.hstack([m.W, nuova_col])
    m.V = vocab.V
    return nuovo_id


def vicinanza_media(m, vocab, parola, riferimenti):
    """Coseno medio tra l'embedding di 'parola' e quelli dei 'riferimenti'.
    Indica quanto la rappresentazione iniziale e' gia' 'sensata'."""
    v = m.E[vocab.tok2id[parola]]
    cs = []
    for r in riferimenti:
        u = m.E[vocab.tok2id[r]]
        cs.append((u @ v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
    return float(np.mean(cs))


def passi_per_imparare(m, vocab, frase_nuova, X_base, Y_base, test, max_passi=4000):
    """Addestra (con rehearsal) finche' il fatto nuovo non e' predetto al top-1.
    Ritorna il numero di passi necessari (o max_passi se non ci riesce)."""
    Xn, Yn = costruisci_esempi([frase_nuova], vocab, m.C)
    Xmix = np.vstack([Xn, X_base]); Ymix = np.concatenate([Yn, Y_base])
    for blocco in range(0, max_passi + 1, 200):
        if m.predici(test[0], 1)[0][0] == test[1]:
            return blocco
        m.train(Xmix, Ymix, passi=200, lr=0.3)
    return max_passi


if __name__ == "__main__":
    np.random.seed(0)

    print("="*64)
    print(" SCENARIO B: aggiungere il token dedicato 'sovrano'")
    print("="*64)
    print(" Test chiave: l'init INTELLIGENTE fa ereditare al token nuovo i")
    print(" comportamenti dei sinonimi GIA' PRIMA di addestrarlo (zero-shot).")
    print(" Misuriamo cosa predice 'il sovrano ___' appena creato, senza")
    print(" alcun training sul token nuovo.\n")

    vicini = ["re", "regina", "principe"]

    for modo in ["casuale", "intelligente"]:
        np.random.seed(0)
        vocab = Vocabolario(FRASI_BASE)
        m = ModelloAttention(vocab, C=4, D=24)
        Xb, Yb = costruisci_esempi(FRASI_BASE, vocab, 4)
        m.train(Xb, Yb, passi=4000, lr=0.5)

        nid = espandi_per_token_nuovo(m, vocab, "sovrano", init=modo, vicini=vicini)
        sens = vicinanza_media(m, vocab, "sovrano", vicini)

        # ZERO-SHOT: senza addestrare nulla, cosa segue "il sovrano"?
        # "il re ..." nel corpus e' seguito da governa/ama/comanda/diventera.
        zs = m.predici(["il", "sovrano"], 3)
        plausibili = {"governa", "ama", "comanda", "diventera"}
        ok_zero = any(tok in plausibili for tok, _ in zs)

        print(f"  init = {modo.upper()}")
        print(f"    vicinanza di 'sovrano' ai sinonimi (coseno): {sens:+.2f}")
        print(f"    zero-shot 'il sovrano ___' (senza training): {zs}")
        print(f"    eredita un comportamento sensato da 're'? "
              f"{'SI' if ok_zero else 'NO'}\n")

    print("="*64)
    print(" LETTURA")
    print("="*64)
    print(" Con init INTELLIGENTE il token nuovo NASCE simile ai sinonimi")
    print(" (coseno alto) e percio' eredita SUBITO, senza training, un")
    print(" comportamento sensato: 'il sovrano ___' si comporta come 'il re'.")
    print(" Con init CASUALE il token parte da una rappresentazione priva di")
    print(" senso (coseno ~0): a freddo predice a caso, e deve imparare tutto.")
    print(" Nei modelli veri la riga nuova si inizializza con la media dei")
    print(" sottopezzi BPE o di parole vicine: stessa identica idea.")

    print("\n" + "-"*64)
    print(" SCENARIO A (promemoria): spesso NON serve un token nuovo.")
    print(" Con un tokenizzatore a sottoparole, 'sovrano' sarebbe gia'")
    print(" rappresentabile come [sov][rano] usando pezzi noti. Aggiungere un")
    print(" token dedicato conviene solo se la parola e' molto frequente o")
    print(" speciale, per non spezzarla ogni volta.")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# Prova a risolverli modificando questo file (o una copia). Le soluzioni non
# sono fornite: l'obiettivo e' sperimentare e osservare i numeri.
#
# 1. (base) Prova vicini 'sbagliati' (es. inizializza 'sovrano' dalla media
#    di lavora/campo): il comportamento zero-shot peggiora?
# 2. (medio) Aggiungi 3 token nuovi in sequenza con estendi_per_token della
#    lib: le matrici crescono correttamente? Verifica le shape.
# 3. (sfida) Implementa l'inizializzazione 'da sottopezzi': spezza la parola
#    nuova in pezzi noti (es. 'sovrano' -> 'sov'+'rano' se fossero token) e
#    media quelli. Discuti quando conviene rispetto ai sinonimi.
#
# ==============================================================================
