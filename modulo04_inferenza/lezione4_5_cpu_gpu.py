"""
==============================================================================
 LEZIONE 4.5 — CPU (anche multi-core) vs GPU: quanto si avvicina davvero?
==============================================================================

LA DOMANDA
----------
"Posso far girare un modello su CPU, magari con piu' core, alla pari di una
GPU?" Risposta breve: in GENERAZIONE (un token alla volta, un utente) ci si
avvicina sorprendentemente; in CALCOLO PARALLELO PURO (prompt lunghi, molti
utenti) no. Vediamo perche', coi numeri.

I DUE TIPI DI PARALLELISMO (la chiave di tutto)
-----------------------------------------------
- GPU: migliaia di unita' di calcolo + banda di memoria altissima (centinaia
  di GB/s, fino a ~1-3 TB/s sulle schede grandi).
- CPU: pochi core potenti (8-64) + banda di memoria molto piu' bassa
  (~50-100 GB/s su desktop, un po' di piu' su server multi-canale).
Aggiungere core CPU aiuta il CALCOLO, ma NON aumenta la banda di memoria.

PERCHE' LA BANDA E' IL VERO COLLO DI BOTTIGLIA IN GENERAZIONE
------------------------------------------------------------
Per generare UN token devi leggere TUTTI i pesi del modello dalla memoria una
volta. Il calcolo per peso e' minimo (una moltiplica-accumula). Quindi:

    tempo per token  ~=  (byte dei pesi) / (banda di memoria)

E' un limite di BANDA, non di core. Ecco il punto cruciale: 100 core non
servono a niente se il canale di memoria resta lo stesso. La generazione e'
"memory-bound": aspetti i dati, non il calcolo. La GPU vince qui soprattutto
perche' ha banda 10-30x maggiore, NON perche' ha piu' core.

QUANDO INVECE I CORE CONTANO (e la CPU arranca)
-----------------------------------------------
Quando processi MOLTI token insieme (prompt lungo, o batch di utenti), ogni
peso letto viene riusato per molti calcoli: diventa "compute-bound". Li' i
migliaia di core GPU spadroneggiano e i pochi core CPU non bastano.

QUESTO FILE
-----------
Stima i token/s in GENERAZIONE per varie taglie e precisioni, su:
  - CPU desktop (banda ~80 GB/s)
  - CPU server multi-canale (banda ~200 GB/s)
  - GPU consumer (banda ~1000 GB/s)
La stima usa proprio  token/s ~= banda / byte_dei_pesi  (limite ideale di
banda). I numeri reali sono piu' bassi per overhead, ma il RAPPORTO tra le
piattaforme e l'andamento con la taglia sono realistici e istruttivi.
==============================================================================
"""

# banda di memoria tipica (GB/s) delle varie piattaforme
BANDA = {
    "CPU desktop (~80 GB/s)":        80,
    "CPU server multi-ch (~200)":   200,
    "GPU consumer (~1000 GB/s)":   1000,
}

# taglie di modello in miliardi di parametri
TAGLIE_B = [0.5, 3, 7, 13, 70, 200]

# byte per parametro secondo la precisione
BYTE = {"fp16": 2.0, "int8": 1.0, "int4": 0.5}


def token_al_secondo(param_miliardi, byte_per_param, banda_GBs):
    """Limite ideale di banda: per ogni token leggi tutti i pesi una volta.
    bytes_pesi = N * byte_per_param ; tempo = bytes / banda ; tps = 1/tempo."""
    bytes_pesi = param_miliardi * 1e9 * byte_per_param
    banda_Bs = banda_GBs * 1e9
    tempo_per_token = bytes_pesi / banda_Bs
    return 1.0 / tempo_per_token


if __name__ == "__main__":
    PREC = "int4"   # la precisione tipica per girare su CPU
    print(f"TOKEN/SECONDO STIMATI IN GENERAZIONE (precisione {PREC})")
    print("(limite ideale di banda; il reale e' ~2-4x piu' lento per overhead)\n")

    intest = f"{'modello':>10}" + "".join(f"{n:>28s}" for n in BANDA)
    print(intest)
    print("-" * len(intest))
    for t in TAGLIE_B:
        riga = f"{t:>8}B "
        for nome, banda in BANDA.items():
            tps = token_al_secondo(t, BYTE[PREC], banda)
            riga += f"{tps:>27.1f} "
        print(riga)

    print("\nLettura (soglia di usabilita': ~5-10 token/s = lettura comoda):")
    print(" - modelli piccoli/medi (<=13B) a int4: la CPU desktop sta gia'")
    print("   nell'ordine di token/s usabili per un singolo utente.")
    print(" - 70B e 200B: su CPU desktop la banda non basta -> pochi token/s o")
    print("   meno; qui la GPU (o piu' GPU) diventa necessaria.")
    print(" - la colonna GPU e' ~12x la CPU desktop: il rapporto e' quasi")
    print("   esattamente il rapporto di BANDA (1000/80), non il rapporto di")
    print("   core. Conferma: in generazione conta la BANDA, non il numero di core.")

    print("\n--- E I CORE? dimostrazione del perche' aggiungerli non basta ---")
    print("Se RADDOPPI i core ma la banda resta uguale, in generazione")
    print("(memory-bound) i token/s NON raddoppiano: restano ~uguali.")
    print("I core aiutano solo la fase compute-bound (prompt lunghi/batch).")
    t = 7
    base = token_al_secondo(t, BYTE[PREC], 80)
    print(f"  es. 7B int4 su CPU desktop: ~{base:.1f} tok/s con 8 core")
    print(f"      con 16 core ma stessa banda 80 GB/s: ~{base:.1f} tok/s (uguale!)")
    print(f"      con 8 core ma banda doppia (160 GB/s): ~{token_al_secondo(t, BYTE[PREC], 160):.1f} tok/s")
    print("  Morale: per la generazione investi in BANDA di memoria, non in core.")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# Prova a risolverli modificando questo file (o una copia). Le soluzioni non
# sono fornite: l'obiettivo e' sperimentare e osservare i numeri.
#
# 1. (base) Aggiungi Apple M-series (banda ~400 GB/s unificata): dove si
#    colloca tra desktop e GPU? Spiega il successo dei Mac per LLM locali.
# 2. (medio) Aggiungi il calcolo del tempo di lettura di un prompt da 10k
#    token (fase compute-bound, ~2*N*param FLOP per token) assumendo
#    100 GFLOPS per la CPU e 100 TFLOPS per la GPU: il rapporto cambia?
# 3. (sfida) Modella l'offloading da SSD (banda ~5 GB/s): a quanti token/s
#    scende un 70B che tiene meta' pesi su disco?
#
# ==============================================================================
