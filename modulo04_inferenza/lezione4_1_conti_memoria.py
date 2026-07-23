"""
==============================================================================
 LEZIONE 4.1 — PERCHE' UN MODELLO DA 200B NON ENTRA IN RAM (i conti della memoria)
==============================================================================

LA DOMANDA
----------
"Perche' non posso far girare un modello da 200 miliardi di parametri senza
RAM/VRAM adeguata?" La risposta e' aritmetica pura, e conviene vederla coi
numeri prima di parlare di trucchi.

IL CONTO BASE
-------------
Memoria per i pesi = (numero di parametri) x (byte per parametro).
I byte per parametro dipendono dalla PRECISIONE con cui salvi ogni numero:
   - float32 (fp32) : 4 byte   -> piena precisione, training classico
   - float16 (fp16) : 2 byte   -> standard per l'inferenza
   - int8           : 1 byte   -> quantizzato a 8 bit
   - int4           : 0.5 byte -> quantizzato a 4 bit
   - int2           : 0.25 byte-> quantizzato a 2 bit (estremo)

Quindi un modello da 200B in fp16 pesa:
   200e9 x 2 byte = 400e9 byte = ~372 GiB  SOLO per i pesi.
Nessuna GPU consumer ha 372 GB. Ecco perche' "non entra".

NON E' SOLO IL PESO
-------------------
Durante l'USO servono anche:
   - la KV-cache (cresce con la lunghezza del contesto: la vediamo in lezione 4.4);
   - le attivazioni temporanee del forward;
   - overhead del runtime.
Ma la voce dominante per i modelli grandi sono i PESI. Per questo la prima
leva e' ridurne i byte: la QUANTIZZAZIONE. Passare da fp16 a int4 divide la
memoria dei pesi per 4 (da ~372 a ~93 GiB): puo' fare la differenza tra
"impossibile" e "gira su una macchina seria".

LE TRE FAMIGLIE DI STRATAGEMMI (le esploriamo nei file successivi)
------------------------------------------------------------------
1) QUANTIZZAZIONE  (lezione 4.2, lezione 4.3): meno byte per peso. La leva piu' potente.
2) OFFLOADING      (lezione 4.4 idea): tieni in VRAM solo gli strati che servono ora,
   gli altri su RAM o disco, spostandoli a turno. Lento ma rende POSSIBILE
   l'impossibile.
3) KV-CACHE mgmt   (lezione 4.4): durante la generazione la memoria cresce col
   contesto; gestirla e' un capitolo a se'.

QUESTO FILE
-----------
Calcola e stampa una tabella memoria-per-precisione per varie taglie di
modello, cosi' "vedi" i numeri invece di crederci sulla parola.
==============================================================================
"""

# byte per parametro a seconda della precisione
BYTE_PER_PARAM = {
    "fp32": 4.0,
    "fp16": 2.0,
    "int8": 1.0,
    "int4": 0.5,
    "int2": 0.25,
}

# taglie di modello (in numero di parametri)
TAGLIE = {
    "0.5B (piccolo)": 0.5e9,
    "7B (laptop forte)": 7e9,
    "70B (server)": 70e9,
    "200B (frontiera)": 200e9,
}

def gib(byte):
    return byte / (1024**3)

def memoria_pesi(n_param, precisione):
    return n_param * BYTE_PER_PARAM[precisione]

if __name__ == "__main__":
    print("MEMORIA SOLO PER I PESI (in GiB)\n")
    intest = f"{'modello':22s}" + "".join(f"{p:>9s}" for p in BYTE_PER_PARAM)
    print(intest)
    print("-" * len(intest))
    for nome, n in TAGLIE.items():
        riga = f"{nome:22s}"
        for prec in BYTE_PER_PARAM:
            riga += f"{gib(memoria_pesi(n, prec)):>9.1f}"
        print(riga)

    print("\nLettura:")
    print(" - un 200B in fp16 chiede ~372 GiB: fuori portata per quasi tutti.")
    print(" - lo stesso 200B in int4 scende a ~93 GiB: ancora tanto, ma")
    print("   gestibile con piu' GPU o con offloading.")
    print(" - in int2 (~47 GiB) entrerebbe quasi in una sola GPU da 48 GB,")
    print("   MA a 2 bit la qualita' crolla se non si fa nulla di intelligente.")
    print("   Come restare forti a 2 bit e' il tema delle lezioni 18 (PTQ) e 19 (QAT).")

    print("\nUn'utile regola a mente:")
    print("   GiB richiesti ~= (miliardi di parametri) x (byte per peso) / 1.07")
    print("   es. 70B x 0.5 byte (int4) / 1.07 ~= 33 GiB")


    # ------------------------------------------------------------------
    # BONUS: LE SCALING LAWS (perche' "piu' grande e' meglio", e quanto)
    # ------------------------------------------------------------------
    # La qualita' dei modelli cresce in modo PREVEDIBILE con parametri (N),
    # dati (T token) e calcolo (C FLOP). Due regole pratiche da ricordare:
    #   1) C ~ 6 * N * T        (FLOP totali di pre-training)
    #   2) Chinchilla: a parita' di calcolo conviene T ~ 20 * N
    #      (un modello da N parametri "vuole" ~20N token di training;
    #       molti modelli storici erano SOTTO-addestrati: troppo grandi
    #       per i loro dati)
    print("\n--- BONUS: le scaling laws in due formule ---")
    for nome, N in [("7B", 7e9), ("70B", 70e9), ("200B", 200e9)]:
        T = 20 * N
        C = 6 * N * T
        print(f"  {nome:>5}: token ottimali ~ {T/1e12:5.1f} T (trilioni),"
              f"  calcolo ~ {C:.1e} FLOP")
    print("  Lettura: raddoppiare il modello 'chiede' il doppio dei dati e")
    print("  il QUADRUPLO del calcolo. E' il motivo economico per cui i")
    print("  modelli piccoli ben addestrati battono i grandi sotto-addestrati.")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# Prova a risolverli modificando questo file (o una copia). Le soluzioni non
# sono fornite: l'obiettivo e' sperimentare e osservare i numeri.
#
# 1. (base) Aggiungi la riga per un modello da 1000B (1T): a quale precisione
#    entrerebbe in 8 GPU da 80 GB?
# 2. (medio) Aggiungi al conto la KV-cache: ~2 * strati * D * 2byte per token
#    di contesto. Quanto pesa un contesto da 100k token su un 70B tipico?
# 3. (sfida) Scrivi una funzione che, dati GB disponibili, dica la taglia
#    massima di modello eseguibile per ogni precisione.
#
# ==============================================================================
