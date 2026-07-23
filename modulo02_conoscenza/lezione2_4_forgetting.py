"""
==============================================================================
 LEZIONE 2.4 — IL CONFRONTO: CATASTROPHIC FORGETTING vs I TRE RIMEDI
==============================================================================

COSA FA QUESTO FILE
-------------------
Mette in fila, con NUMERI, quello che abbiamo costruito. Vogliamo insegnare un
fatto nuovo ("il re comanda l -> esercito") e misurare DUE cose:

  A) ACCURATEZZA NUOVA  : il modello ha imparato il fatto nuovo?
  B) ACCURATEZZA VECCHIA: quanti dei fatti vecchi sono ancora corretti?

Confrontiamo quattro strategie:

  0) INGENUO   : continuo il gradient descent SOLO sui dati nuovi.
                 -> impara il nuovo ma DIMENTICA i vecchi (forgetting!).
  1) REHEARSAL : gradient descent su nuovi + campione di vecchi.
                 -> impara il nuovo SENZA dimenticare (il rimedio classico).
  2) LoRA+reh. : congelo l'originale, addestro un adapter su nuovi+vecchi.
  3) MEMORIA   : non addestro nulla, scrivo il fatto in una tabella esterna.

MORALE
------
"Continuare ad addestrare" alla cieca rompe il modello. Il continual learning
e' tutto qui: aggiungere il nuovo PRESERVANDO il vecchio. Ogni metodo lo fa
in modo diverso (mescolando dati, isolando i pesi, o uscendo dai pesi).
==============================================================================
"""
import numpy as np
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from comune import FRASI, Vocabolario, costruisci_esempi, softmax
from modello import ModelloAttention
from lezione2_2_lora import AdapterLoRA, estendi_vocab_e_modello
from lezione2_3_memoria_esterna import MemoriaEsterna


def accuratezza(pred_fn, casi):
    """Frazione di casi (contesto, atteso) predetti correttamente al top-1."""
    ok = 0
    for ctx, atteso in casi:
        top = pred_fn(ctx)[0][0]
        ok += (top == atteso)
    return ok / len(casi)


def prepara():
    vocab = Vocabolario(FRASI)
    C = 4
    m = ModelloAttention(vocab, C=C, D=16)
    X, Y = costruisci_esempi(FRASI, vocab, C)
    m.train(X, Y)
    return vocab, C, m, X, Y


# casi di test "vecchi" (presi dal corpus originale) e "nuovo"
CASI_VECCHI = [
    (["il","principe","diventera"], "re"),
    (["la","principessa","diventera"], "regina"),
    (["l","uomo","lavora","nel"], "campo"),
    (["il","re","governa","il"], "regno"),
    (["la","donna","lavora","nel"], "campo"),
]
CASO_NUOVO = (["il","re","comanda","l"], "esercito")


if __name__ == "__main__":
    print("=" * 60)
    print(" 0) METODO INGENUO: gradient descent solo sui dati nuovi")
    print("=" * 60)
    vocab, C, m, X, Y = prepara()
    estendi_vocab_e_modello(m, vocab, ["comanda","esercito"])
    Xn, Yn = costruisci_esempi(["il re comanda l esercito"], vocab, C)
    # alleno il modello INTERO solo sul nuovo
    m.train(Xn, Yn, passi=1500, lr=0.3)
    pred = lambda ctx: m.predici(ctx, 1)
    print(f"  fatto nuovo appreso?   {accuratezza(pred,[CASO_NUOVO]):.0%}")
    print(f"  fatti vecchi ok?       {accuratezza(pred,CASI_VECCHI):.0%}   <-- FORGETTING")

    print("\n" + "=" * 60)
    print(" 1) REHEARSAL: gradient descent su nuovi + vecchi")
    print("=" * 60)
    vocab, C, m, X, Y = prepara()
    estendi_vocab_e_modello(m, vocab, ["comanda","esercito"])
    Xn, Yn = costruisci_esempi(["il re comanda l esercito"], vocab, C)
    Xmix = np.vstack([Xn, X]); Ymix = np.concatenate([Yn, Y])
    m.train(Xmix, Ymix, passi=1500, lr=0.3)
    pred = lambda ctx: m.predici(ctx, 1)
    print(f"  fatto nuovo appreso?   {accuratezza(pred,[CASO_NUOVO]):.0%}")
    print(f"  fatti vecchi ok?       {accuratezza(pred,CASI_VECCHI):.0%}")

    print("\n" + "=" * 60)
    print(" 2) LoRA + rehearsal: adapter su nuovi + vecchi, W congelato")
    print("=" * 60)
    vocab, C, m, X, Y = prepara()
    estendi_vocab_e_modello(m, vocab, ["comanda","esercito"])
    Xn, Yn = costruisci_esempi(["il re comanda l esercito"], vocab, C)
    Xmix = np.vstack([Xn, X]); Ymix = np.concatenate([Yn, Y])
    adapter = AdapterLoRA(m.D, vocab.V, r=2)
    adapter.train(m, Xmix, Ymix, passi=3000, lr=0.3)
    pred = lambda ctx: adapter.predici(m, vocab, ctx, 1)
    print(f"  fatto nuovo appreso?   {accuratezza(pred,[CASO_NUOVO]):.0%}")
    print(f"  fatti vecchi ok?       {accuratezza(pred,CASI_VECCHI):.0%}")

    print("\n" + "=" * 60)
    print(" 3) MEMORIA ESTERNA: nessun training, una riga in tabella")
    print("=" * 60)
    vocab, C, m, X, Y = prepara()
    estendi_vocab_e_modello(m, vocab, ["comanda","esercito"])
    mem = MemoriaEsterna(soglia=0.85)
    mem.memorizza(m.rappresentazione(["il","re","comanda","l"]),
                  vocab.tok2id["esercito"], nota="re comanda esercito")
    def pred_mem(ctx):
        q = m.rappresentazione(ctx)
        val, sim, _ = mem.recupera(q)
        if val is not None and sim >= mem.soglia:
            return [(vocab.id2tok[val], 1.0)]
        return m.predici(ctx, 1)
    print(f"  fatto nuovo appreso?   {accuratezza(pred_mem,[CASO_NUOVO]):.0%}")
    print(f"  fatti vecchi ok?       {accuratezza(pred_mem,CASI_VECCHI):.0%}")

    print("\n" + "=" * 60)
    print(" RIASSUNTO")
    print("=" * 60)
    print(" Ingenuo  : impara il nuovo, DIMENTICA il vecchio. <- il problema.")
    print(" Rehearsal: nuovo + vecchio insieme -> nessun oblio. Tocca i pesi.")
    print(" LoRA     : pesi originali congelati, adapter piccolo. Modulare.")
    print(" Memoria  : zero training, conoscenza fuori dai pesi. Reversibile.")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# Prova a risolverli modificando questo file (o una copia). Le soluzioni non
# sono fornite: l'obiettivo e' sperimentare e osservare i numeri.
#
# 1. (base) Nel metodo ingenuo, riduci i passi di training da 1500 a 100:
#    il forgetting diminuisce? C'e' un punto dove impari il nuovo senza
#    rompere i vecchi?
# 2. (medio) Nel rehearsal, usa solo META' dei dati vecchi: basta?
#    E un quarto? Trova il minimo.
# 3. (sfida) Aggiungi un QUINTO metodo: fine-tuning solo dell'ultima matrice
#    W (congela E e attention). E' una via di mezzo tra ingenuo e LoRA?
#
# ==============================================================================
