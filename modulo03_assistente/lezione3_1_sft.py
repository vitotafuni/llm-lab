"""
==============================================================================
 LEZIONE 3.1 — DA MODELLO DI LINGUAGGIO AD ASSISTENTE (SFT)
==============================================================================

IL SALTO CONCETTUALE PIU' IMPORTANTE DEL CORSO
----------------------------------------------
Tutto cio' che abbiamo costruito finora COMPLETA il testo: dagli "il re" e
prosegue "governa il regno". Ma ChatGPT/Claude non completano: RISPONDONO.
Se scrivi "chi governa il regno?" un puro completatore proseguirebbe magari
con altre domande simili (e' quello che segue una domanda nei testi!), non
con la risposta. Come si passa da completatore ad assistente?

LA RISPOSTA E' SORPRENDENTEMENTE SEMPLICE: ALTRI DATI, STESSO MECCANISMO
------------------------------------------------------------------------
Si chiama SUPERVISED FINE-TUNING (SFT): si prende il modello pre-addestrato
e lo si continua ad addestrare (stessa identica next-token prediction!) su
esempi di DIALOGO formattati con token speciali:

     <q> chi governa il regno <a> il re governa il regno

Il modello impara che dopo "<a>" viene LA RISPOSTA alla domanda tra <q> e
<a>. Nessuna nuova matematica: e' la lezione 1.1 con dati diversi. E' il
"chat template" dei modelli veri (i vari <|user|>, <|assistant|>): quando
scrivi a ChatGPT, il tuo testo viene INCORNICIATO in questi token speciali
prima di arrivare al modello.

DUE CONSEGUENZE PROFONDE
------------------------
1) L'"assistente" e' un COMPORTAMENTO APPRESO, non un'architettura diversa.
   Stesso Transformer, stessi pesi (quasi): cambia la distribuzione dei dati.
2) Il pre-training da' la CONOSCENZA, l'SFT da' la FORMA. Per questo l'SFT
   richiede pochi dati (migliaia di dialoghi vs miliardi di token): non deve
   insegnare il mondo, solo il formato "domanda -> risposta".

ATTENZIONE AL FORGETTING (il modulo 2 torna utile!)
---------------------------------------------------
L'SFT e' pur sempre training: fatto male, il modello impara a rispondere ma
DIMENTICA la lingua (catastrophic forgetting, lezione 2.4). Il rimedio e' lo
stesso: mescolare dati di dialogo e dati di pre-training (rehearsal).

COSA FA QUESTO FILE
-------------------
1) Pre-addestra il solito modello sul corpus (il "modello base").
2) Mostra che il modello base NON risponde alle domande (completa e basta).
3) Fa SFT su pochi dialoghi con token speciali <q>/<a> (+ rehearsal).
4) Mostra che ORA risponde. Stessa architettura, altro comportamento.
==============================================================================
"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
import numpy as np
from comune import FRASI, Vocabolario, costruisci_esempi
from modello import ModelloAttention


# --- i dati di dialogo (il "dataset SFT") -----------------------------------
# NB: le risposte usano solo parole del corpus + i token speciali.
DIALOGHI = [
    "<q> chi governa il regno <a> il re",
    "<q> chi ama il re <a> la regina",
    "<q> chi diventera re <a> il principe",
    "<q> chi lavora nel campo <a> l uomo",
    "<q> chi e una donna regale <a> la regina",
    "<q> chi ama la principessa <a> il principe",
]

def genera_greedy(m, vocab, prompt, n=3):
    seq = prompt.split()
    for _ in range(n):
        seq.append(m.predici(seq, 1)[0][0])
    return " ".join(seq)


if __name__ == "__main__":
    np.random.seed(0)

    # vocabolario: corpus + dialoghi (i token speciali <q>/<a> nascono qui)
    vocab = Vocabolario(FRASI + DIALOGHI)
    m = ModelloAttention(vocab, C=4, D=24)

    # ------------------- FASE 1: PRE-TRAINING (solo corpus) -----------------
    Xb, Yb = costruisci_esempi(FRASI, vocab, 4)
    print("--- FASE 1: pre-training sul corpus (il 'modello base') ---")
    m.train(Xb, Yb, passi=4000, verbose=False)

    print("\nIl modello base COMPLETA il testo (e' cio' per cui e' addestrato):")
    print("  'il re'          ->", genera_greedy(m, vocab, "il re"))
    print("  'la principessa' ->", genera_greedy(m, vocab, "la principessa"))

    print("\nMa NON risponde alle domande (mai visto il formato <q>/<a>):")
    for d in DIALOGHI[:3]:
        domanda = d.split(" <a> ")[0] + " <a>"
        completa = genera_greedy(m, vocab, domanda, n=2)
        continuazione = completa[len(domanda):].strip()
        print(f"  {domanda:38s} -> {continuazione}")

    # ------------------- FASE 2: SFT (dialoghi + rehearsal) -----------------
    Xd, Yd = costruisci_esempi(DIALOGHI, vocab, 4)
    # rehearsal: dialoghi + corpus, per non dimenticare la lingua (lez. 10!)
    Xmix = np.vstack([Xd, Xb]); Ymix = np.concatenate([Yd, Yb])
    print("\n--- FASE 2: SFT su 6 dialoghi (+ rehearsal col corpus) ---")
    m.train(Xmix, Ymix, passi=3000, lr=0.3, verbose=False)

    print("\nADESSO risponde (stessa architettura, comportamento nuovo):")
    for d in DIALOGHI[:4]:
        domanda = d.split(" <a> ")[0] + " <a>"
        attesa = d.split(" <a> ")[1]
        risposta = genera_greedy(m, vocab, domanda, n=len(attesa.split()))
        risposta = risposta[len(domanda)+1:]
        ok = "OK" if risposta == attesa else f"(attesa: {attesa})"
        print(f"  {domanda:38s} -> {risposta:14s} {ok}")

    print("\nE ha ancora la 'lingua' di base? (il rehearsal doveva preservarla)")
    print("  'il re'          ->", genera_greedy(m, vocab, "il re"))

    print("\n--- LA LEZIONE ---")
    print(" L'assistente non e' un'architettura: e' un COMPORTAMENTO appreso")
    print(" con la stessa next-token prediction su dati formattati a dialogo.")
    print(" I chat template dei modelli veri (<|user|>, <|assistant|>) sono")
    print(" esattamente i nostri <q>/<a>. Pre-training = conoscenza;")
    print(" SFT = forma. E il forgetting del modulo 2 e' il rischio n.1.")
    print("\n Limite onesto: con 6 dialoghi il modello MEMORIZZA le risposte,")
    print(" non generalizza a domande nuove. Nei modelli veri i dialoghi sono")
    print(" milioni e la generalizzazione emerge. Il MECCANISMO e' questo.")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# 1. (base) Fai una domanda con parole del corpus ma MAI vista nei dialoghi
#    (es. '<q> chi governa <a>'): il modello generalizza o va a caso?
# 2. (medio) Togli il rehearsal (SFT solo sui dialoghi): le risposte
#    funzionano ancora? E la generazione 'il re ...'? Collega alla lez. 10.
# 3. (sfida) Aggiungi un token <fine> a fine risposta e insegna al modello
#    a FERMARSI: e' il meccanismo con cui gli assistenti veri sanno quando
#    smettere di generare (il token di stop).
# ==============================================================================
