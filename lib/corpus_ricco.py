"""
==============================================================================
 corpus_ricco.py — UN CORPUS PROGETTATO PER STRESSARE I METODI
==============================================================================

PERCHE' SERVE
-------------
Col corpus piccolo di 'comune.py' i tre metodi (rehearsal, LoRA, memoria)
sembrano tutti perfetti: 100%/100%. Ma e' un'illusione dovuta alla poverta'
dei dati. Per trovare il VERO vincitore serve un corpus che crei le
condizioni in cui i metodi si comportano DIVERSAMENTE.

COSA ABBIAMO MESSO DENTRO (apposta)
-----------------------------------
1) PIU' "FAMIGLIE" DI FRASI che condividono struttura -> le rappresentazioni
   si somigliano -> l'editing tende a "colare" (collaterale). Mette in
   difficolta' lezione 2.1.

2) FATTI RIPETUTI in forme diverse (parafrasi) -> permette di misurare se un
   metodo GENERALIZZA o solo MEMORIZZA. Es. la capitale espressa come
   "X capitale di Y" e "la capitale di Y e X".

3) FATTI che POTREMO CONTRADDIRE dopo (per il test "correggere" vs
   "aggiungere"). Es. "il drago custodisce l oro": poi proveremo a
   insegnare che custodisce "il tesoro".

4) ABBASTANZA VARIETA' perche' il forgetting, quando c'e', si VEDA nei numeri
   (tanti fatti vecchi da poter sbagliare).

STRUTTURA
---------
Le frasi sono raggruppate per tema, ma il modello le vede tutte insieme.
Esportiamo anche elenchi di "fatti testabili" (contesto -> atteso) che i
benchmark useranno per misurare accuratezza in modo pulito.
==============================================================================
"""

# --- corpus di addestramento ------------------------------------------------
FRASI_RICCHE = [
    # famiglia "regno" (strutture molto simili -> rappresentazioni vicine)
    "il re governa il regno", "la regina governa il regno",
    "il re comanda l esercito", "la regina comanda l esercito",
    "il principe diventera re", "la principessa diventera regina",
    "il re ama la regina", "la regina ama il re",
    "il principe ama la principessa", "la principessa ama il principe",
    # famiglia "mestieri"
    "l uomo lavora nel campo", "la donna lavora nel mercato",
    "il fabbro forgia la spada", "il contadino coltiva il grano",
    "il pescatore prende il pesce", "il mugnaio macina il grano",
    # famiglia "capitali" (fatti che ripeteremo in parafrasi)
    "roma e la capitale d italia", "parigi e la capitale di francia",
    "la capitale d italia e roma", "la capitale di francia e parigi",
    # famiglia "creature" (fatti che poi CONTRADDIREMO)
    "il drago custodisce l oro", "il lupo caccia nella foresta",
    "il drago vola sopra la montagna", "il lupo ulula alla luna",
    # famiglia "colori/oggetti"
    "il cielo e di colore azzurro", "il sangue e di colore rosso",
    "l erba e di colore verde", "il sole e di colore giallo",
]

# --- fatti vecchi testabili: (contesto, token_atteso) -----------------------
# usati per misurare quanto un metodo PRESERVA cio' che il modello sapeva.
FATTI_VECCHI = [
    (["il","re","governa","il"], "regno"),
    (["la","regina","comanda","l"], "esercito"),
    (["il","principe","diventera"], "re"),
    (["la","principessa","diventera"], "regina"),
    (["il","fabbro","forgia","la"], "spada"),
    (["il","contadino","coltiva","il"], "grano"),
    (["roma","e","la","capitale"], "d"),
    (["il","drago","custodisce","l"], "oro"),
    (["il","lupo","caccia","nella"], "foresta"),
    (["il","cielo","e","di"], "colore"),
    (["il","sangue","e","di"], "colore"),
    (["l","erba","e","di"], "colore"),
]

# --- fatti NUOVI da iniettare in sequenza (per il test cumulativo) ----------
# ognuno e' una frase nuova; il contesto/atteso serve a verificarne l'appreso.
FATTI_NUOVI_SEQUENZA = [
    ("il cavaliere protegge il castello",
     (["il","cavaliere","protegge","il"], "castello")),
    ("il mago lancia un incantesimo",
     (["il","mago","lancia","un"], "incantesimo")),
    ("la strega prepara una pozione",
     (["la","strega","prepara","una"], "pozione")),
    ("il bardo canta una ballata",
     (["il","bardo","canta","una"], "ballata")),
    ("il ladro ruba una gemma",
     (["il","ladro","ruba","una"], "gemma")),
]

# --- un fatto da CORREGGERE (contraddice il corpus) -------------------------
# il corpus dice: drago custodisce -> oro. Vogliamo cambiarlo in -> tesoro.
FATTO_CORREZIONE = {
    "frase_nuova": "il drago custodisce il tesoro",
    "contesto":   ["il","drago","custodisce","il"],
    "vecchio":    "oro",
    "nuovo":      "tesoro",
}

# --- una PARAFRASI mai vista, per testare la GENERALIZZAZIONE ----------------
# insegniamo "lisbona e la capitale di portogallo" e testiamo se il modello
# risponde anche alla forma girata "la capitale di portogallo e ___".
FATTO_GENERALIZZAZIONE = {
    "frasi_train": ["lisbona e la capitale di portogallo"],
    "test_visto":  (["lisbona","e","la","capitale"], "di"),
    "test_parafrasi": (["la","capitale","di","portogallo"], "lisbona"),
}

if __name__ == "__main__":
    from comune import Vocabolario
    tutte = (FRASI_RICCHE
             + [f for f, _ in FATTI_NUOVI_SEQUENZA]
             + [FATTO_CORREZIONE["frase_nuova"]]
             + FATTO_GENERALIZZAZIONE["frasi_train"])
    v = Vocabolario(tutte)
    print(f"Frasi base: {len(FRASI_RICCHE)}")
    print(f"Fatti vecchi testabili: {len(FATTI_VECCHI)}")
    print(f"Fatti nuovi in sequenza: {len(FATTI_NUOVI_SEQUENZA)}")
    print(f"Vocabolario totale (incl. estensioni): {v.V} token")
