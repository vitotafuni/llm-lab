"""
==============================================================================
 LEZIONE 3.3 — L'HARNESS: stesso modello, risultati completamente diversi
==============================================================================

LA DOMANDA DA CUI NASCE QUESTA LEZIONE
--------------------------------------
"Com'e' possibile che LO STESSO modello (es. lo stesso Claude/Opus) dia
risultati di ragionamento completamente diversi dentro Claude Code rispetto
a un altro ambiente agentico? E' pur sempre lo stesso modello!"

E' l'osservazione giusta, e la risposta e' il concetto piu' sottovalutato
del mondo LLM: l'HARNESS (l'impalcatura attorno al modello).

COS'E' L'HARNESS
----------------
Il modello e' una funzione: contesto -> distribuzione sul prossimo token.
Punto. TUTTO il resto e' harness:
  - il SYSTEM PROMPT (le istruzioni invisibili che incorniciano la richiesta);
  - i TOOL (che azioni puo' compiere: leggere file, eseguire codice, cercare);
  - il LOOP AGENTICO (pianifica -> agisci -> osserva il risultato -> correggi);
  - la GESTIONE DEL CONTESTO (cosa mettere nella finestra, cosa riassumere,
    cosa buttare quando lo spazio finisce);
  - la VERIFICA (l'output viene controllato? i test vengono eseguiti? gli
    errori vengono RIDATI al modello perche' si corregga?).

Due prodotti con lo stesso identico modello ma harness diversi ottengono
risultati diversi perche' il modello NON vede mai il tuo input "nudo": vede
cio' che l'harness costruisce. Un harness che esegue i test e restituisce
gli errori trasforma un modello che "sbaglia al primo colpo" in un sistema
che converge alla soluzione. E' anche il motivo per cui lo stesso modello
ottiene punteggi diversi sugli stessi benchmark a seconda dello scaffold
usato per valutarlo.

LA FORMULA MENTALE
------------------
    prestazione osservata = modello x harness
Il modello fissa il TETTO delle capacita'; l'harness decide quanto di quel
tetto viene RAGGIUNTO. Per questo "i risultati di ragionamento" sembrano
diversi: il ragionamento grezzo e' lo stesso, ma un harness buono lo fa
lavorare su contesto migliore, con feedback, con possibilita' di ritentare.

COSA FA QUESTO FILE (la dimostrazione quantitativa)
---------------------------------------------------
Prendiamo UN modello (sempre lo stesso, congelato) e un compito che il
modello da solo non sa garantire: "genera una continuazione grammaticalmente
valida che CONTENGA una parola bersaglio". Lo stesso modello viene messo
dentro TRE harness:

  A) ONE-SHOT (greedy nudo): genera e basta. Nessun vincolo, nessun controllo.
  B) BEST-OF-N + VALIDATORE: campiona N candidati, un validatore scarta
     quelli non validi o senza bersaglio, si sceglie il migliore.
     (= verifica a valle: l'output viene CONTROLLATO prima di essere accettato)
  C) PLANNER CON RICERCA: l'harness esplora sistematicamente le
     continuazioni valide (lookahead), tiene quelle col bersaglio e fa
     scegliere al modello la piu' probabile.
     (= pianificare prima di agire: la strategia sta nell'harness,
        la conoscenza resta nel modello)

Il "validatore" e' il nostro analogo dei test/compilatore/linter di un
harness vero. Misuriamo successo e COSTO (chiamate al modello): gli harness
migliori spendono di piu'. Anche questo e' realistico: qualita' agentica si
paga in calcolo.
==============================================================================
"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
import numpy as np
from comune import FRASI, Vocabolario, costruisci_esempi, softmax
from modello import ModelloAttention


# --- il "validatore": l'analogo dei test/compilatore di un harness vero ----
def costruisci_bigrammi(frasi):
    ok = set()
    for f in frasi:
        p = f.split()
        for a, b in zip(p[:-1], p[1:]):
            ok.add((a, b))
    return ok

def valida(seq, bigrammi):
    """La sequenza rispetta la 'grammatica' del corpus? (ogni bigramma visto)"""
    p = seq.split()
    return all((a, b) in bigrammi for a, b in zip(p[:-1], p[1:]))


# --- i tre harness (STESSO modello dentro) ----------------------------------
def probs(m, seq):
    ids = m._ctx_ids(seq.split())
    p, _, _ = m.forward(np.array([ids]))
    return p[0]

def harness_A_oneshot(m, vocab, prompt, bersaglio, n=3):
    """Greedy nudo: il modello genera, nessuno controlla niente."""
    seq, calls = prompt, 0
    for _ in range(n):
        p = probs(m, seq); calls += 1
        seq += " " + vocab.id2tok[int(np.argmax(p))]
    return seq, calls

def harness_B_bestofN(m, vocab, prompt, bersaglio, bigrammi, N=12, n=3, seed=0):
    """Campiona N candidati (T=1.3), il VALIDATORE filtra, si tiene il
    migliore (valido + contiene il bersaglio, a max probabilita')."""
    rng = np.random.default_rng(seed)
    migliore, calls = None, 0
    for _ in range(N):
        seq = prompt
        for _ in range(n):
            p = probs(m, seq); calls += 1
            logit = np.log(p + 1e-12) / 1.3
            p = softmax(logit[None, :])[0]
            seq += " " + vocab.id2tok[int(rng.choice(len(p), p=p))]
        if valida(seq, bigrammi) and bersaglio in seq.split()[len(prompt.split()):]:
            migliore = seq
            break
    return (migliore or seq), calls

def harness_C_planner(m, vocab, prompt, bersaglio, bigrammi, n=3):
    """PIANIFICAZIONE: esplora sistematicamente il grafo dei bigrammi validi
    (lookahead completo a n passi), tiene solo i percorsi che contengono il
    bersaglio, e sceglie quello a cui il MODELLO da' probabilita' massima.
    E' l'analogo di un agente che pianifica prima di agire: la conoscenza
    resta nel modello (lo score), la STRATEGIA sta nell'harness (la ricerca)."""
    calls = [0]

    def logp_seq(seq_tokens):
        """log-probabilita' del percorso secondo il modello."""
        lp, seq = 0.0, prompt
        for t in seq_tokens:
            p = probs(m, seq); calls[0] += 1
            lp += np.log(p[vocab.tok2id[t]] + 1e-12)
            seq += " " + t
        return lp

    ultima = prompt.split()[-1]
    candidati = []
    def dfs(tok, percorso):
        if len(percorso) == n:
            if bersaglio in percorso:
                candidati.append(list(percorso))
            return
        for succ in [b for (a, b) in bigrammi if a == tok]:
            percorso.append(succ)
            dfs(succ, percorso)
            percorso.pop()
    dfs(ultima, [])

    if not candidati:                       # nessun piano possibile: fallback
        return harness_A_oneshot(m, vocab, prompt, bersaglio, n)
    migliore = max(candidati, key=logp_seq)
    return prompt + " " + " ".join(migliore), calls[0]


if __name__ == "__main__":
    np.random.seed(0)
    vocab = Vocabolario(FRASI)
    m = ModelloAttention(vocab, C=4, D=16)
    X, Y = costruisci_esempi(FRASI, vocab, 4)
    print("--- addestro UNA volta il modello: da qui in poi e' CONGELATO ---")
    m.train(X, Y, verbose=False)
    BIG = costruisci_bigrammi(FRASI)

    # i compiti: (prompt, parola che DEVE comparire nella continuazione)
    COMPITI = [
        ("il re", "regno"), ("la regina", "regno"),
        ("il principe", "principessa"), ("la donna", "campo"),
        ("il re", "regina"), ("la regina", "re"),
        ("l uomo", "campo"), ("il principe", "re"),
    ]

    def successo(seq, prompt, bersaglio):
        gen = seq.split()[len(prompt.split()):]
        return valida(seq, BIG) and bersaglio in gen

    print(f"\nCOMPITO: continua il prompt con 3 token validi che contengano il bersaglio")
    print(f"{'harness':>26} | {'successi':>9} | {'chiamate al modello':>20}")
    print("-" * 62)
    for nome, fn in [("A) one-shot (nudo)", harness_A_oneshot),
                     ("B) best-of-N + validatore",
                      lambda m,v,p,b: harness_B_bestofN(m,v,p,b,BIG)),
                     ("C) planner con ricerca",
                      lambda m,v,p,b: harness_C_planner(m,v,p,b,BIG))]:
        ok, tot_calls = 0, 0
        for prompt, bersaglio in COMPITI:
            seq, calls = fn(m, vocab, prompt, bersaglio)
            ok += successo(seq, prompt, bersaglio)
            tot_calls += calls
        print(f"{nome:>26} | {ok:>4}/{len(COMPITI):<4} | {tot_calls:>20}")

    print("\nEsempio concreto (prompt 'il re', bersaglio 'regno'):")
    for nome, fn in [("A", harness_A_oneshot),
                     ("B", lambda m,v,p,b: harness_B_bestofN(m,v,p,b,BIG)),
                     ("C", lambda m,v,p,b: harness_C_planner(m,v,p,b,BIG))]:
        seq, _ = fn(m, vocab, "il re", "regno")
        print(f"  harness {nome}: '{seq}'")

    print("\n--- LA LEZIONE ---")
    print(" I PESI non sono mai cambiati: e' lo STESSO identico modello.")
    print(" Cambia solo l'impalcatura attorno -- validazione, feedback, retry --")
    print(" e i risultati cambiano drasticamente. Nota anche la colonna dei")
    print(" costi: l'harness migliore SPENDE di piu' in chiamate. E' il")
    print(" trade-off reale dei sistemi agentici: qualita' contro calcolo.")
    print("\n Ora sai rispondere alla domanda: 'stesso modello, prodotti diversi,")
    print(" risultati diversi -- come mai?' Prestazione = modello x harness.")
    print(" Il modello fissa il tetto; l'harness decide quanto lo raggiungi.")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# 1. (base) In B, varia N (3, 12, 50): traccia successo vs costo. Dove
#    smette di valere la pena? (E' il tuning reale del best-of-N.)
# 2. (medio) Rompi il validatore (accetta tutto): B torna al livello di A?
#    Cosa ti dice sul fatto che l'harness vale quanto il suo VERIFICATORE?
# 3. (sfida) Aggiungi un harness D con "riflessione": genera con A, valida,
#    e se fallisce RIGENERA aggiungendo al contesto l'informazione di cosa
#    era sbagliato (es. vietando il primo token errato). Confronta con B e C:
#    e' il principio del self-correction loop degli agenti veri.
# ==============================================================================
