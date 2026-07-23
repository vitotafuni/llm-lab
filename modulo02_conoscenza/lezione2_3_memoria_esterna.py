"""
==============================================================================
 LEZIONE 2.3 — MEMORIA ESTERNA (kNN / la radice del RAG)
==============================================================================

L'IDEA
------
Strategia ancora piu' radicale: NON tocchiamo affatto il modello. Niente edit,
niente adapter. Teniamo una TABELLA ESTERNA di fatti, ognuno memorizzato come
coppia (chiave, valore):
   chiave = la rappresentazione di contesto di una situazione
   valore = il token (o il fatto) corretto in quella situazione.

Al momento di predire:
   1) calcoliamo la rappresentazione del contesto corrente (la "query");
   2) cerchiamo nella tabella la chiave piu' simile (vicino piu' prossimo);
   3) se la somiglianza supera una soglia, usiamo il valore memorizzato;
   altrimenti lasciamo rispondere il modello base.

Niente catastrophic forgetting: i pesi non cambiano MAI. Aggiungere conoscenza
= aggiungere una riga alla tabella. Rimuoverla = togliere la riga. Reversibile,
ispezionabile, immediato.

LEGAME COL RAG
--------------
Il RAG (Retrieval-Augmented Generation) fa esattamente questo ma a livello di
TESTO: cerca documenti rilevanti e li passa al modello. Qui lavoriamo a
livello di RAPPRESENTAZIONI, che e' la versione piu' "interna" della stessa
idea (vicina ai modelli kNN-LM). In entrambi i casi la conoscenza vive FUORI
dai pesi, in un archivio che possiamo aggiornare quando vogliamo.

DIFFERENZA CHIAVE vs lezione 2.1/lezione 2.2
--------------------------
- lezione 2.1 (editing): modifica i pesi. Rischio collaterale.
- lezione 2.2 (LoRA): aggiunge pesi addestrabili. Serve (un po' di) addestramento.
- lezione 2.3 (memoria): NESSUN peso cambia, NESSUN addestramento. Solo memorizza e
  recupera. In compenso devi pagare una ricerca a ogni predizione e la
  qualita' dipende da quanto sono buone le rappresentazioni del modello base.

DA OSSERVARE
------------
- insegniamo "il re comanda l -> esercito" SOLO scrivendolo in tabella.
- la predizione usa la memoria quando la situazione combacia, e il modello
  base quando no. Nessun fatto vecchio puo' rompersi: il modello e' intatto.
==============================================================================
"""
import numpy as np
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from comune import FRASI, Vocabolario, costruisci_esempi
from modello import ModelloAttention


class MemoriaEsterna:
    """Tabella di (chiave_rappresentazione -> token_id). Recupero per coseno."""
    def __init__(self, soglia=0.85):
        self.chiavi = []     # lista di vettori (D,)
        self.valori = []     # lista di token_id
        self.note = []       # descrizione leggibile
        self.soglia = soglia

    def memorizza(self, chiave, token_id, nota=""):
        self.chiavi.append(chiave / (np.linalg.norm(chiave) + 1e-9))
        self.valori.append(token_id)
        self.note.append(nota)

    def recupera(self, query):
        if not self.chiavi:
            return None, 0.0, None
        q = query / (np.linalg.norm(query) + 1e-9)
        sim = np.array([q @ k for k in self.chiavi])
        i = int(np.argmax(sim))
        return self.valori[i], float(sim[i]), self.note[i]


def predici_con_memoria(m, vocab, mem, parole, k=3):
    query = m.rappresentazione(parole)
    val, sim, nota = mem.recupera(query)
    if val is not None and sim >= mem.soglia:
        return [(vocab.id2tok[val], 1.0)], f"MEMORIA (sim={sim:.2f}, '{nota}')"
    # fallback sul modello base
    return m.predici(parole, k), "MODELLO BASE"


if __name__ == "__main__":
    vocab = Vocabolario(FRASI)
    C = 4
    m = ModelloAttention(vocab, C=C, D=16)
    X, Y = costruisci_esempi(FRASI, vocab, C)
    print("--- TRAINING DEL MODELLO BASE (poi MAI piu' toccato) ---")
    m.train(X, Y, verbose=True)

    # aggiungiamo i token nuovi solo al vocabolario (per poterli nominare),
    # ma NON addestriamo nulla.
    for t in ["comanda", "esercito"]:
        vocab.lista.append(t); vocab.tok2id[t] = len(vocab.lista)-1
        vocab.id2tok[len(vocab.lista)-1] = t; vocab.V += 1

    mem = MemoriaEsterna(soglia=0.85)

    print("\n--- PRIMA (memoria vuota) ---")
    pred, fonte = predici_con_memoria(m, vocab, mem, ["il","re","governa","il"])
    print("dopo 'il re governa il':", pred, "->", fonte)

    # MEMORIZZIAMO il fatto nuovo: chiave = rappresentazione del contesto,
    # valore = il token che vogliamo. Nessun addestramento.
    chiave = m.rappresentazione(["il","re","governa","il"])
    mem.memorizza(chiave, vocab.tok2id["esercito"], nota="il re governa l'esercito")

    print("\n--- DOPO aver scritto UNA riga in memoria ---")
    pred, fonte = predici_con_memoria(m, vocab, mem, ["il","re","governa","il"])
    print("dopo 'il re governa il':", pred, "->", fonte)

    print("\n--- I FATTI VECCHI? (impossibile romperli: pesi intatti) ---")
    for ctx in [["il","principe","diventera"], ["l","uomo","lavora","nel"], ["la"]]:
        pred, fonte = predici_con_memoria(m, vocab, mem, ctx)
        print(f"dopo {' '.join(ctx):28s}:", pred, "->", fonte)

    print("\nLa memoria interviene solo quando la situazione combacia con una")
    print("chiave salvata; altrimenti risponde il modello base, intatto.")
    print("Aggiungere/togliere conoscenza = aggiungere/togliere righe. Zero training.")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# Prova a risolverli modificando questo file (o una copia). Le soluzioni non
# sono fornite: l'obiettivo e' sperimentare e osservare i numeri.
#
# 1. (base) Abbassa la soglia a 0.5: la memoria 'ruba' contesti che non
#    dovrebbe? Trova la soglia che massimizza i fatti corretti totali.
# 2. (medio) Memorizza 5 fatti e misura se le chiavi interferiscono tra loro
#    (recuperi il fatto sbagliato?).
# 3. (sfida) Implementa la rimozione di un fatto dalla memoria e verifica che
#    il comportamento torni quello del modello base. Confronta con quanto
#    sarebbe difficile 'rimuovere' un fatto dai pesi (lezione 2.1).
#
# ==============================================================================
