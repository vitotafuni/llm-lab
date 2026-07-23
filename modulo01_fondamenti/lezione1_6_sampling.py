"""
==============================================================================
 LEZIONE 1.6 — GENERARE TESTO: sampling, temperatura, top-k/top-p, perplexity
==============================================================================

IL BUCO CHE COLMIAMO
--------------------
Finora abbiamo sempre preso il token PIU' PROBABILE (argmax, detto "greedy").
Ma i modelli veri non fanno (solo) cosi'. Il modello produce una
DISTRIBUZIONE di probabilita' sul token successivo: come la trasformiamo in
una scelta? Questa decisione — il SAMPLING — e' il primo pomello che chiunque
usi un LLM incontra, ed e' il motivo per cui ChatGPT non risponde mai due
volte uguale.

LE STRATEGIE
------------
1) GREEDY (argmax): sempre il piu' probabile. Deterministico, ma tende a
   loop e ripetizioni, e non esplora mai alternative valide.

2) CAMPIONAMENTO CON TEMPERATURA T: campiona dalla distribuzione dopo aver
   diviso i logits per T.
      T -> 0   : si avvicina al greedy (la distribuzione si "appuntisce")
      T = 1    : la distribuzione originale del modello
      T > 1    : la distribuzione si "appiattisce" -> piu' creativo/caotico
   Matematicamente: softmax(logits / T).

3) TOP-K: campiona solo tra i K token piu' probabili (azzera il resto).
   Taglia la "coda" di token improbabili che con T alta rovinano il testo.

4) TOP-P (nucleus): campiona dal piu' piccolo insieme di token la cui
   probabilita' cumulata supera P (es. 0.9). Adattivo: se il modello e'
   sicuro l'insieme e' piccolo, se e' incerto e' grande. E' il default di
   molti sistemi reali.

PERPLEXITY: quanto e' "sorpreso" il modello
-------------------------------------------
Abbiamo sempre usato la loss (cross-entropy). La PERPLEXITY e' solo
   PPL = exp(loss)
ma ha un'interpretazione bellissima: "tra quanti token il modello e'
mediamente indeciso". PPL=1: certezza assoluta. PPL=V (dimensione del
vocabolario): tira a caso. E' LA metrica classica dei modelli di linguaggio:
quando leggi "il modello X ha perplexity 5.2 su WikiText", ora sai cosa
significa.

COSA FA QUESTO FILE
-------------------
Addestra il solito modello, poi genera dallo STESSO prompt con strategie e
temperature diverse, cosi' VEDI l'effetto. Infine calcola la perplexity sul
corpus.
==============================================================================
"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
import numpy as np
from comune import FRASI, Vocabolario, costruisci_esempi, softmax
from modello import ModelloAttention


def probs_prossimo(m, parole):
    """Distribuzione di probabilita' sul token successivo dato il contesto."""
    ids = m._ctx_ids(parole)
    p, _, _ = m.forward(np.array([ids]))
    return p[0]


def campiona(m, parole, T=1.0, top_k=None, top_p=None, rng=None):
    """Sceglie il prossimo token secondo la strategia richiesta."""
    rng = rng or np.random.default_rng()
    p = probs_prossimo(m, parole)

    # temperatura: ri-scala i logits (qui: log p / T, poi ri-normalizza)
    logits = np.log(p + 1e-12) / T
    p = softmax(logits[None, :])[0]

    # top-k: tieni solo i k piu' probabili
    if top_k is not None:
        soglia = np.sort(p)[-top_k]
        p = np.where(p >= soglia, p, 0.0)
        p = p / p.sum()

    # top-p (nucleus): il piu' piccolo insieme con massa cumulata >= top_p
    if top_p is not None:
        ordine = np.argsort(p)[::-1]
        cum = np.cumsum(p[ordine])
        taglio = np.searchsorted(cum, top_p) + 1
        maschera = np.zeros_like(p); maschera[ordine[:taglio]] = 1.0
        p = p * maschera
        p = p / p.sum()

    return int(rng.choice(len(p), p=p))


def genera(m, vocab, prompt, n=5, seed=None, **kw):
    rng = np.random.default_rng(seed)
    seq = prompt.split()
    for _ in range(n):
        seq.append(vocab.id2tok[campiona(m, seq, rng=rng, **kw)])
    return " ".join(seq)


def perplexity(m, X, Y):
    """PPL = exp(cross-entropy media). 'Tra quanti token e' indeciso'."""
    probs, _, _ = m.forward(X)
    loss = -np.log(probs[np.arange(len(X)), Y] + 1e-9).mean()
    return float(np.exp(loss)), float(loss)


if __name__ == "__main__":
    np.random.seed(0)
    vocab = Vocabolario(FRASI)
    m = ModelloAttention(vocab, C=4, D=16)
    X, Y = costruisci_esempi(FRASI, vocab, 4)
    print("--- addestro il modello ---")
    m.train(X, Y, verbose=False)

    prompt = "il re"
    print(f"\n--- STESSO PROMPT ('{prompt}'), STRATEGIE DIVERSE ---")
    print("\nGREEDY (deterministico: sempre uguale):")
    for s in range(2):
        # greedy = temperatura ~0
        print("  ", genera(m, vocab, prompt, T=0.01, seed=s))

    for T in [0.7, 1.0, 2.0]:
        print(f"\nTEMPERATURA T={T} (3 campioni):")
        for s in range(3):
            print("  ", genera(m, vocab, prompt, T=T, seed=s))

    print("\nTOP-K=3 con T=1.5 (creativo ma senza la coda dei token assurdi):")
    for s in range(3):
        print("  ", genera(m, vocab, prompt, T=1.5, top_k=3, seed=s))

    print("\nTOP-P=0.9 con T=1.5 (nucleus, adattivo):")
    for s in range(3):
        print("  ", genera(m, vocab, prompt, T=1.5, top_p=0.9, seed=s))

    ppl, loss = perplexity(m, X, Y)
    print(f"\n--- PERPLEXITY SUL CORPUS ---")
    print(f"  loss = {loss:.3f}  ->  PPL = exp(loss) = {ppl:.2f}")
    print(f"  Lettura: il modello e' mediamente indeciso tra ~{ppl:.1f} token.")
    print(f"  (Vocabolario = {vocab.V} token: tirare a caso darebbe PPL~{vocab.V}.)")
    print("\n  Nota: la PPL non puo' scendere a 1 qui, perche' il corpus e'")
    print("  genuinamente ambiguo (dopo 're' possono venire piu' parole).")
    print("  E' lo stesso motivo per cui la loss non scendeva a zero (lez. 01).")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# 1. (base) Genera 10 frasi a T=5.0: cosa succede? E a T=0.001? Collega i due
#    estremi a 'ripetitivo' vs 'incoerente'.
# 2. (medio) Misura la DIVERSITA': genera 50 frasi per ogni T in
#    [0.3, 1.0, 2.0] e conta quante sono distinte. Traccia la curva.
# 3. (sfida) Implementa la penalita' di ripetizione (riduci la probabilita'
#    dei token gia' generati) e mostra un caso in cui il greedy entra in
#    loop e la penalita' lo salva.
# ==============================================================================
