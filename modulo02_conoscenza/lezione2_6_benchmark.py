"""
==============================================================================
 LEZIONE 2.6 — IL BENCHMARK DI STRESS: chi vince DAVVERO?
==============================================================================

LO SCOPO
--------
In lezione 2.4, col corpus povero, tutti i metodi facevano 100%/100%: impossibile
distinguerli. Qui usiamo 'corpus_ricco.py' e tre prove dure che separano i
metodi. Per ognuna misuriamo DUE numeri:
   NUOVO   = quanto bene e' stata appresa/corretta la conoscenza nuova
   VECCHIO = quanti dei 12 fatti preesistenti sopravvivono (anti-forgetting)

LE TRE PROVE
------------
PROVA A — AGGIORNAMENTI IN SEQUENZA (5 fatti, uno dopo l'altro)
   E' la prova del forgetting CUMULATIVO. Iniettiamo 5 fatti nuovi in
   successione e dopo ognuno ri-misuriamo i fatti vecchi. I metodi che
   toccano i pesi rischiano di degradarli passo dopo passo.

PROVA B — CORREGGERE un fatto gia' creduto (drago: oro -> tesoro)
   Piu' duro che aggiungere: bisogna SPEGNERE l'associazione vecchia. Misura
   se il metodo riesce davvero a sovrascrivere e non solo ad "affiancare".

PROVA C — GENERALIZZAZIONE (parafrasi mai vista)
   Insegniamo un fatto in una forma e testiamo una forma diversa. Distingue
   chi IMPARA il fatto da chi MEMORIZZA la stringa. Tipico tallone d'Achille
   della memoria esterna basata su match.

I METODI A CONFRONTO
--------------------
   1) INGENUO   — fine-tuning del modello intero solo sui dati nuovi.
   2) REHEARSAL — fine-tuning su nuovi + campione di vecchi.
   3) LoRA+reh. — adapter a rango basso, originale congelato, su nuovi+vecchi.
   4) MEMORIA   — tabella esterna kNN, nessun training.

COME LEGGERE I RISULTATI
------------------------
Nessun metodo e' "il migliore" in assoluto: vincono prove diverse. Il
benchmark serve a far emergere i TRADE-OFF reali. Alla fine stampiamo una
tabella e un commento su chi domina ciascuna prova e perche'.
==============================================================================
"""
import numpy as np
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from comune import Vocabolario, costruisci_esempi, softmax
from modello import ModelloAttention
from lezione2_2_lora import AdapterLoRA
from lezione2_3_memoria_esterna import MemoriaEsterna
import corpus_ricco as cr


# ----------------------------------------------------------------------------
# preparazione: un vocabolario che conosce GIA' tutti i token (presenti e
# futuri), cosi' non dobbiamo ridimensionare le matrici a meta' esperimento.
# ----------------------------------------------------------------------------
def tutti_i_testi():
    testi = list(cr.FRASI_RICCHE)
    testi += [f for f, _ in cr.FATTI_NUOVI_SEQUENZA]
    testi += [cr.FATTO_CORREZIONE["frase_nuova"]]
    testi += cr.FATTO_GENERALIZZAZIONE["frasi_train"]
    return testi

VOCAB = Vocabolario(tutti_i_testi())
C = 4

def nuovo_modello_base(passi=5000):
    m = ModelloAttention(VOCAB, C=C, D=24)
    X, Y = costruisci_esempi(cr.FRASI_RICCHE, VOCAB, C)
    m.train(X, Y, passi=passi, lr=0.5)
    return m, X, Y

def acc(pred_fn, casi):
    return np.mean([pred_fn(ctx)[0][0] == att for ctx, att in casi])

def esempi_da(frasi):
    return costruisci_esempi(frasi, VOCAB, C)


# ============================================================================
# PROVA A — aggiornamenti in sequenza
# ============================================================================
def prova_A():
    print("\n" + "="*64)
    print(" PROVA A — 5 AGGIORNAMENTI IN SEQUENZA (forgetting cumulativo)")
    print("="*64)
    print(f"{'dopo k fatti':>14} | {'INGENUO':>16} | {'REHEARSAL':>16} | "
          f"{'LoRA':>16} | {'MEMORIA':>16}")
    print(f"{'':>14} | {'nuovo/vecch':>16} | {'nuovo/vecch':>16} | "
          f"{'nuovo/vecch':>16} | {'nuovo/vecch':>16}")
    print("-"*92)

    # stato per ciascun metodo
    m_ing, Xb, Yb = nuovo_modello_base()
    m_reh, _, _ = nuovo_modello_base()
    m_lora, _, _ = nuovo_modello_base()
    adapter = AdapterLoRA(m_lora.D, VOCAB.V, r=4)
    m_mem, _, _ = nuovo_modello_base()
    mem = MemoriaEsterna(soglia=0.80)

    Xacc = Xb.copy(); Yacc = Yb.copy()       # accumulo dati per rehearsal
    fatti_nuovi_visti = []

    for k, (frase, test) in enumerate(cr.FATTI_NUOVI_SEQUENZA, 1):
        Xn, Yn = esempi_da([frase])
        fatti_nuovi_visti.append(test)

        # 1) INGENUO: addestra il modello intero SOLO sul nuovo fatto.
        # lr basso: vogliamo mostrare il FORGETTING (degrado dei vecchi), non
        # un'esplosione numerica dei pesi.
        m_ing.train(Xn, Yn, passi=400, lr=0.1)

        # 2) REHEARSAL: nuovo + tutti i vecchi accumulati
        Xacc = np.vstack([Xacc, Xn]); Yacc = np.concatenate([Yacc, Yn])
        m_reh.train(Xacc, Yacc, passi=800, lr=0.3)

        # 3) LoRA + rehearsal sull'adapter
        adapter.train(m_lora, Xacc, Yacc, passi=800, lr=0.3)

        # 4) MEMORIA: scrivi una riga
        ctx_ids = test[0]
        mem.memorizza(m_mem.rappresentazione(ctx_ids),
                      VOCAB.tok2id[test[1]], nota=frase)

        # --- predittori
        p_ing  = lambda c: m_ing.predici(c, 1)
        p_reh  = lambda c: m_reh.predici(c, 1)
        p_lora = lambda c: adapter.predici(m_lora, VOCAB, c, 1)
        def p_mem(c):
            q = m_mem.rappresentazione(c)
            val, sim, _ = mem.recupera(q)
            if val is not None and sim >= mem.soglia:
                return [(VOCAB.id2tok[val], 1.0)]
            return m_mem.predici(c, 1)

        def riga(pf):
            n = acc(pf, fatti_nuovi_visti)      # nuovi appresi finora
            v = acc(pf, cr.FATTI_VECCHI)        # vecchi preservati
            return f"{n:>5.0%}/{v:>5.0%}"

        print(f"{k:>14} | {riga(p_ing):>16} | {riga(p_reh):>16} | "
              f"{riga(p_lora):>16} | {riga(p_mem):>16}")

    print("\n  Lettura: 'nuovo' = % dei fatti nuovi gia' iniettati che il")
    print("  metodo predice; 'vecch' = % dei 12 fatti originali preservati.")


# ============================================================================
# PROVA B — correggere un fatto gia' creduto
# ============================================================================
def prova_B():
    print("\n" + "="*64)
    print(" PROVA B — CORREGGERE un fatto (drago: oro -> tesoro)")
    print("="*64)
    cor = cr.FATTO_CORREZIONE
    test_nuovo = (cor["contesto"], cor["nuovo"])
    test_vecchio_andato = (cor["contesto"], cor["vecchio"])  # NON deve piu' valere

    risultati = {}

    # INGENUO
    m, Xb, Yb = nuovo_modello_base()
    Xn, Yn = esempi_da([cor["frase_nuova"]])
    m.train(Xn, Yn, passi=600, lr=0.1)
    risultati["INGENUO"] = (
        m.predici(cor["contesto"],1)[0][0] == cor["nuovo"],
        acc(lambda c: m.predici(c,1), cr.FATTI_VECCHI))

    # REHEARSAL
    m, Xb, Yb = nuovo_modello_base()
    Xn, Yn = esempi_da([cor["frase_nuova"]])
    # nel rehearsal NON includiamo il vecchio fatto contraddetto (lo stiamo
    # correggendo!), ma includiamo gli altri vecchi per non dimenticarli.
    Xmix = np.vstack([Xn, Xb]); Ymix = np.concatenate([Yn, Yb])
    m.train(Xmix, Ymix, passi=1200, lr=0.3)
    risultati["REHEARSAL"] = (
        m.predici(cor["contesto"],1)[0][0] == cor["nuovo"],
        acc(lambda c: m.predici(c,1), cr.FATTI_VECCHI))

    # LoRA
    m, Xb, Yb = nuovo_modello_base()
    Xn, Yn = esempi_da([cor["frase_nuova"]])
    Xmix = np.vstack([Xn, Xb]); Ymix = np.concatenate([Yn, Yb])
    ad = AdapterLoRA(m.D, VOCAB.V, r=4)
    ad.train(m, Xmix, Ymix, passi=2500, lr=0.3)
    risultati["LoRA"] = (
        ad.predici(m, VOCAB, cor["contesto"],1)[0][0] == cor["nuovo"],
        acc(lambda c: ad.predici(m, VOCAB, c,1), cr.FATTI_VECCHI))

    # MEMORIA
    m, Xb, Yb = nuovo_modello_base()
    mem = MemoriaEsterna(soglia=0.80)
    mem.memorizza(m.rappresentazione(cor["contesto"]),
                  VOCAB.tok2id[cor["nuovo"]], nota="correzione drago")
    def p_mem(c):
        q = m.rappresentazione(c)
        val, sim, _ = mem.recupera(q)
        if val is not None and sim >= mem.soglia:
            return [(VOCAB.id2tok[val], 1.0)]
        return m.predici(c, 1)
    risultati["MEMORIA"] = (
        p_mem(cor["contesto"])[0][0] == cor["nuovo"],
        acc(p_mem, cr.FATTI_VECCHI))

    print(f"  {'metodo':>10} | {'correzione riuscita':>20} | {'vecchi preservati':>18}")
    print("  " + "-"*54)
    for nome, (ok, v) in risultati.items():
        print(f"  {nome:>10} | {('SI' if ok else 'NO'):>20} | {v:>17.0%}")
    print("\n  Correggere e' piu' duro di aggiungere: il metodo deve SPEGNERE")
    print("  l'associazione vecchia, non solo affiancarne una nuova.")


# ============================================================================
# PROVA C — generalizzazione a una parafrasi mai vista
# ============================================================================
def prova_C():
    print("\n" + "="*64)
    print(" PROVA C — GENERALIZZAZIONE (forma girata mai vista)")
    print("="*64)
    g = cr.FATTO_GENERALIZZAZIONE
    visto = g["test_visto"]
    paraf = g["test_parafrasi"]

    def valuta(nome, p_visto, p_paraf):
        a = p_visto[0][0] == visto[1]
        b = p_paraf[0][0] == paraf[1]
        print(f"  {nome:>10} | visto: {('OK' if a else 'no'):>3} | "
              f"parafrasi mai vista: {('OK' if b else 'no'):>3}")

    # INGENUO / REHEARSAL / LoRA: addestrano sulla frase 'vista'
    m, Xb, Yb = nuovo_modello_base()
    Xn, Yn = esempi_da(g["frasi_train"])
    Xmix = np.vstack([Xn, Xb]); Ymix = np.concatenate([Yn, Yb])
    m.train(Xmix, Ymix, passi=1500, lr=0.3)
    valuta("REHEARSAL", m.predici(visto[0],1), m.predici(paraf[0],1))

    m2, Xb2, Yb2 = nuovo_modello_base()
    Xmix2 = np.vstack([Xn, Xb2]); Ymix2 = np.concatenate([Yn, Yb2])
    ad = AdapterLoRA(m2.D, VOCAB.V, r=4)
    ad.train(m2, Xmix2, Ymix2, passi=2500, lr=0.3)
    valuta("LoRA", ad.predici(m2,VOCAB,visto[0],1), ad.predici(m2,VOCAB,paraf[0],1))

    # MEMORIA: salva solo la forma 'vista'
    m3, _, _ = nuovo_modello_base()
    mem = MemoriaEsterna(soglia=0.80)
    mem.memorizza(m3.rappresentazione(visto[0]), VOCAB.tok2id[visto[1]], nota="visto")
    def p_mem(c):
        q = m3.rappresentazione(c)
        val, sim, _ = mem.recupera(q)
        if val is not None and sim >= mem.soglia:
            return [(VOCAB.id2tok[val], 1.0)]
        return m3.predici(c, 1)
    valuta("MEMORIA", p_mem(visto[0]), p_mem(paraf[0]))

    print("\n  La memoria recupera bene cio' che ha salvato, ma sulla forma")
    print("  girata deve sperare che la rappresentazione sia simile: spesso no.")


if __name__ == "__main__":
    np.random.seed(0)
    prova_A()
    prova_B()
    prova_C()
    print("\n" + "="*64)
    print(" CONCLUSIONE")
    print("="*64)
    print(" Non esiste un vincitore unico: ogni prova premia proprieta' diverse.")
    print(" - sequenza lunga  -> rehearsal e memoria reggono; l'ingenuo crolla.")
    print(" - correzione      -> i metodi che toccano i pesi sovrascrivono;")
    print("                      la memoria affianca (dipende dalla soglia).")
    print(" - generalizzazione-> i pesi possono generalizzare; la memoria")
    print("                      tende a memorizzare la forma esatta.")
    print(" Il 100%/100% di lezione 2.4 era un artefatto del corpus troppo semplice.")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# Prova a risolverli modificando questo file (o una copia). Le soluzioni non
# sono fornite: l'obiettivo e' sperimentare e osservare i numeri.
#
# 1. (base) Aggiungi un sesto fatto alla sequenza della Prova A: i trend
#    reggono?
# 2. (medio) Nella Prova C, aggiungi al corpus ricco ALTRE 3 coppie di
#    parafrasi capitale/citta'. La generalizzazione migliora? Quante coppie
#    servono perche' emerga la struttura?
# 3. (sfida) Progetta una Prova D che misuri qualcosa che le prove A-C non
#    vedono (es. fatti in conflitto tra loro) e implementala.
#
# ==============================================================================
