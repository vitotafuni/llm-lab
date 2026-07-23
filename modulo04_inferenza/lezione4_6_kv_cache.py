"""
==============================================================================
 LEZIONE 4.6 — LA KV-CACHE: perche' generare e' veloce e i contesti lunghi
                            mangiano memoria
==============================================================================

IL PROBLEMA (nascosto in tutte le lezioni precedenti)
-----------------------------------------------------
Nell'attention causale, per predire il token t+1 il modello guarda TUTTI i
token 1..t: calcola le loro Key e Value e le confronta con la Query del
token corrente. Generando token per token, l'approccio ingenuo RICALCOLA
ogni volta K e V di TUTTO il passato:

   token 1:  calcola K,V di 1 token
   token 2:  RICALCOLA K,V di 2 token
   token 3:  RICALCOLA K,V di 3 token
   ...
   token t:  RICALCOLA K,V di t token      -> costo totale ~ t^2 / 2

Ma K e V del token 7 NON CAMBIANO MAI dopo che il token 7 e' stato
processato (dipendono solo da lui e dai pesi). Ricalcolarli e' puro spreco.

LA SOLUZIONE: MEMORIZZA K E V (la KV-cache)
-------------------------------------------
Calcola K,V di ogni token UNA volta sola, salvale, e a ogni nuovo token
calcola solo la Query nuova + le K,V del nuovo token, riusando la cache per
tutto il passato. Il costo per token diventa ~costante: da quadratico a
lineare sull'intera generazione. E' il motivo per cui i LLM generano decine
di token al secondo invece di rallentare progressivamente.

IL PREZZO: LA MEMORIA
---------------------
La cache va TENUTA in memoria, e cresce linearmente col contesto:

   memoria KV = 2 (K e V) x strati x token_di_contesto x D x byte
                [x teste, gia' incluso in D nei modelli reali]

Per un modello tipo 70B (80 strati, D=8192, fp16) un contesto da 100k token
costa DECINE di GB di sola cache -- spesso piu' dei pesi quantizzati! Ecco
il legame con la lezione 4.1 (conti della memoria) e 21 (banda): il contesto
lungo non e' "gratis", e' un secondo modello da tenere in RAM.

COSA FA QUESTO FILE
-------------------
1) Implementa una singola testa di attention causale in due versioni:
   INGENUA (ricalcola tutto a ogni passo) e CON CACHE (riusa K,V).
2) Verifica che producono ESATTAMENTE lo stesso output (la cache non e'
   un'approssimazione: e' pura eliminazione di lavoro ripetuto).
3) Conta le operazioni: quadratico vs lineare, con la crescita misurata.
4) Calcola la memoria della cache per modelli reali a vari contesti.
==============================================================================
"""
import numpy as np

np.random.seed(0)
D = 32                      # dimensione del modello (una testa)
Wq = np.random.randn(D, D) * 0.1
Wk = np.random.randn(D, D) * 0.1
Wv = np.random.randn(D, D) * 0.1

def softmax(z):
    z = z - z.max(); e = np.exp(z); return e / e.sum()


def genera_ingenuo(embedding_seq):
    """A ogni passo RICALCOLA K,V di tutto il passato. Conta le proiezioni."""
    out, ops = [], 0
    for t in range(1, len(embedding_seq) + 1):
        X = embedding_seq[:t]              # tutto il passato, ogni volta
        K = X @ Wk; V = X @ Wv             # RICALCOLATE da zero: t proiezioni
        ops += 2 * t                       # (K e V per t token)
        q = X[-1] @ Wq; ops += 1
        a = softmax(q @ K.T / np.sqrt(D))
        out.append(a @ V)
    return np.array(out), ops


def genera_con_cache(embedding_seq):
    """K,V calcolate UNA volta per token e messe in cache. Stesso risultato."""
    out, ops = [], 0
    K_cache, V_cache = [], []
    for t in range(len(embedding_seq)):
        x = embedding_seq[t]
        K_cache.append(x @ Wk)             # solo il token NUOVO
        V_cache.append(x @ Wv)
        q = x @ Wq
        ops += 3                           # k, v, q del solo token nuovo
        K = np.array(K_cache); V = np.array(V_cache)
        a = softmax(q @ K.T / np.sqrt(D))
        out.append(a @ V)
    return np.array(out), ops


def memoria_kv_GB(strati, D_modello, token, byte=2):
    """Memoria della KV-cache: 2 x strati x token x D x byte."""
    return 2 * strati * token * D_modello * byte / 1e9


if __name__ == "__main__":
    # 1+2) stessa uscita, lavoro diverso
    seq = np.random.randn(40, D)
    y1, ops1 = genera_ingenuo(seq)
    y2, ops2 = genera_con_cache(seq)
    print("--- CORRETTEZZA ---")
    print(f"  output identici? {np.allclose(y1, y2)}")
    print("  (la cache NON approssima: elimina solo lavoro ripetuto)")

    # 3) crescita del costo
    print("\n--- COSTO (proiezioni K/V/Q calcolate) ---")
    print(f"{'token generati':>15} | {'ingenuo':>9} | {'con cache':>9} | {'risparmio':>9}")
    for n in [10, 40, 160, 640]:
        s = np.random.randn(n, D)
        _, o1 = genera_ingenuo(s)
        _, o2 = genera_con_cache(s)
        print(f"{n:>15} | {o1:>9} | {o2:>9} | {o1/o2:>8.1f}x")
    print("  L'ingenuo cresce QUADRATICAMENTE, la cache LINEARMENTE:")
    print("  piu' generi, piu' la cache vince. Ecco perche' esiste.")

    # 4) il prezzo: la memoria su modelli reali
    print("\n--- IL PREZZO: memoria della cache su modelli reali (fp16) ---")
    print(f"{'modello':>22} | {'ctx 4k':>8} | {'ctx 32k':>8} | {'ctx 100k':>9}")
    for nome, strati, Dm in [("7B  (32 strati, 4096)", 32, 4096),
                             ("70B (80 strati, 8192)", 80, 8192)]:
        r = [memoria_kv_GB(strati, Dm, t) for t in (4_000, 32_000, 100_000)]
        print(f"{nome:>22} | {r[0]:>6.1f}GB | {r[1]:>6.1f}GB | {r[2]:>7.1f}GB")
    print("\n  Un 70B con contesto 100k: ~131 GB di SOLA cache, piu' dei pesi")
    print("  quantizzati a 4 bit (~35 GB, lezione 4.1)! Il contesto lungo e'")
    print("  un secondo modello da tenere in memoria. Per questo esistono")
    print("  tecniche come la quantizzazione della cache e la sliding window.")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# 1. (base) Aggiungi il caso 'ctx 1M' alla tabella: quanti GB per il 70B?
#    Confrontali con la RAM del tuo computer.
# 2. (medio) Misura anche il TEMPO (time.perf_counter) delle due versioni
#    su 2000 token: il rapporto rispecchia quello delle operazioni?
# 3. (sfida) Implementa la SLIDING WINDOW: tieni in cache solo gli ultimi
#    W token (scarta i piu' vecchi). Verifica che memoria e costo diventano
#    costanti, e discuti COSA si perde (il modello 'dimentica' l'inizio).
# ==============================================================================
