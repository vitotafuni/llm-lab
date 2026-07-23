"""
==============================================================================
 LEZIONE 3.2 — IMPARARE DALLE PREFERENZE (RLHF e DPO)
==============================================================================

IL PROBLEMA CHE L'SFT NON RISOLVE
---------------------------------
L'SFT (lezione 3.1) insegna il FORMATO: rispondi alla domanda. Ma tra due
risposte entrambe "corrette", quale e' MIGLIORE? Piu' utile, piu' chiara,
piu' sicura, del tono giusto? Non esiste un dataset di "risposte perfette":
la qualita' e' piu' facile da GIUDICARE che da SCRIVERE. Da qui l'idea:
invece di mostrare al modello la risposta giusta, mostragli COPPIE di
risposte e digli quale preferisci.

DA RLHF A DPO
-------------
- RLHF (la via storica di ChatGPT): (1) raccogli preferenze umane tra coppie
  di risposte; (2) addestra un REWARD MODEL che impara a prevedere il
  giudizio umano; (3) usa reinforcement learning (PPO) per spingere il
  modello verso risposte ad alto reward, con un vincolo a non allontanarsi
  troppo dal modello di partenza. Potente ma complesso e instabile.

- DPO (Direct Preference Optimization, 2023): la scoperta che si puo'
  saltare il reward model e l'RL. Esiste una loss DIRETTA sulle coppie:

    L = -log sigmoid( beta * [ (log p(scelta) - log p_ref(scelta))
                             - (log p(scartata) - log p_ref(scartata)) ] )

  In parole: aumenta la probabilita' della risposta scelta e diminuisci
  quella scartata, MA misurando tutto RELATIVAMENTE a un modello di
  riferimento congelato (p_ref = il modello prima del DPO). Il riferimento
  e' l'ancora: impedisce al modello di stravolgersi pur di accontentare le
  preferenze (il "reward hacking").

PERCHE' SERVE L'ANCORA (p_ref)
------------------------------
Senza riferimento, il modo piu' facile di aumentare p(scelta)-p(scartata)
e' distruggere tutto il resto della distribuzione. Con il riferimento, il
modello viene premiato solo per spostamenti MIRATI rispetto a dove era.
Ritrovi un tema del corso: aggiungere comportamento nuovo SENZA distruggere
il vecchio (modulo 2!). beta regola quanto e' rigida l'ancora.

COSA FA QUESTO FILE
-------------------
1) Parte dal modello SFT della lezione 3.1 (sa gia' rispondere).
2) Definisce PREFERENZE di stile: tra due risposte valide, preferiamo
   quella "regale" (es. dopo "il re e un uomo" preferiamo "regale" a
   "giovane").
3) Applica la loss DPO (implementata a mano, gradiente incluso) SOLO sulla
   matrice di uscita W, col riferimento congelato.
4) Mostra lo spostamento delle probabilita': il modello ora preferisce lo
   stile scelto, senza aver mai visto una "risposta giusta", solo confronti.
==============================================================================
"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
import numpy as np
from comune import FRASI, Vocabolario, costruisci_esempi, softmax
from modello import ModelloAttention


# preferenze: (contesto, token_scelto, token_scartato).
# NOTA DIDATTICA: il corpus fa gia' preferire 'regale' dopo questi contesti.
# NOI preferiamo 'giovane': cosi' vediamo il DPO PIEGARE lo stile CONTRO il
# prior del pre-training -- che e' esattamente il suo mestiere.
PREFERENZE = [
    (["re", "e", "un", "uomo"],       "giovane", "regale"),
    (["regina", "e", "una", "donna"], "giovane", "regale"),
]


def logp_token(m, W, ctx_parole, token):
    """log p(token | contesto) usando una W specifica (m per il contesto)."""
    ids = m._ctx_ids(ctx_parole)
    ctx, _ = m.contesto(np.array([ids]))
    p = softmax(ctx[0] @ W)
    return float(np.log(p[m.vocab.tok2id[token]] + 1e-12)), ctx[0]


def dpo_step(m, W, W_ref, preferenze, beta=2.0, lr=0.5):
    """Un passo di DPO sulla sola matrice W (contesto/embedding congelati).
    Gradiente derivato a mano dalla loss DPO."""
    gradW = np.zeros_like(W)
    loss_tot = 0.0
    for ctx_parole, scelto, scartato in preferenze:
        lp_c, h = logp_token(m, W, ctx_parole, scelto)
        lp_r, _ = logp_token(m, W, ctx_parole, scartato)
        lpref_c, _ = logp_token(m, W_ref, ctx_parole, scelto)
        lpref_r, _ = logp_token(m, W_ref, ctx_parole, scartato)

        margine = beta * ((lp_c - lpref_c) - (lp_r - lpref_r))
        s = 1.0 / (1.0 + np.exp(margine))        # sigmoid(-margine)
        loss_tot += -np.log(1.0 - s + 1e-12)     # -log sigmoid(margine)

        # DERIVATA (fatta con cura, il segno e' facile da sbagliare):
        #   dL/d margine = -sigmoid(-margine) = -s
        #   d margine/d lp_scelto = +beta ; d margine/d lp_scartato = -beta
        #   d lp(token)/dW = outer(h, onehot(token) - p)
        # quindi dL/dW = beta*s* [ outer(h, e_scartato - p) - outer(h, e_scelto - p) ]
        #             = beta*s* outer(h, e_scartato - e_scelto)
        p = softmax(h @ W)
        e_c = np.eye(len(p))[m.vocab.tok2id[scelto]]
        e_r = np.eye(len(p))[m.vocab.tok2id[scartato]]
        gradW += beta * s * np.outer(h, e_r - e_c)
    W -= lr * gradW / len(preferenze)
    return loss_tot / len(preferenze)


if __name__ == "__main__":
    np.random.seed(0)
    vocab = Vocabolario(FRASI)
    m = ModelloAttention(vocab, C=4, D=24)
    X, Y = costruisci_esempi(FRASI, vocab, 4)
    print("--- pre-training del modello (come sempre) ---")
    m.train(X, Y, passi=4000, verbose=False)

    W_ref = m.W.copy()          # il RIFERIMENTO congelato (l'ancora)
    W = m.W.copy()              # la copia che il DPO modifichera'

    def stampa_prob(titolo, W_cur):
        print(f"\n{titolo}")
        for ctx, sc, sr in PREFERENZE:
            ids = m._ctx_ids(ctx)
            c, _ = m.contesto(np.array([ids]))
            p = softmax(c[0] @ W_cur)
            print(f"  dopo '{' '.join(ctx)}': "
                  f"p({sc})={p[vocab.tok2id[sc]]:.2f}  "
                  f"p({sr})={p[vocab.tok2id[sr]]:.2f}")

    stampa_prob("PRIMA del DPO (il pre-training fa preferire 'regale'):", W)

    print("\n--- DPO: 400 passi GENTILI (beta=0.5, lr=0.05) ---")
    print("  (con spinta troppo aggressiva -- beta=2, lr=0.5 -- la preferenza")
    print("   si piega ma DANNEGGIA altri fatti: e' il tema del modulo 2 che")
    print("   ritorna. La gentilezza dell'update E' parte del metodo.)")
    for step in range(400):
        loss = dpo_step(m, W, W_ref, PREFERENZE, beta=0.5, lr=0.05)
        if step % 100 == 0:
            print(f"  passo {step:3d}  loss DPO = {loss:.4f}")

    stampa_prob("DOPO il DPO (la preferenza ha piegato il prior):", W)

    # l'ancora ha funzionato? il resto del modello e' intatto?
    print("\nGli ALTRI fatti sono intatti? (l'ancora doveva proteggerli)")
    for ctx in [["il","principe","diventera"], ["l","uomo","lavora","nel"]]:
        ids = m._ctx_ids(ctx)
        c, _ = m.contesto(np.array([ids]))
        tok = vocab.id2tok[int(np.argmax(softmax(c[0] @ W)))]
        print(f"  dopo '{' '.join(ctx)}' -> {tok}")

    print("\n--- LA LEZIONE ---")
    print(" Nessuno ha mostrato al modello una 'risposta giusta': solo COPPIE")
    print(" con una preferenza. La loss DPO sposta le probabilita' verso lo")
    print(" stile scelto, e il riferimento congelato impedisce di stravolgere")
    print(" il resto. E' (in miniatura) come i modelli veri imparano a essere")
    print(" utili, onesti e innocui: giudizi comparativi, non risposte d'oro.")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# 1. (base) Porta beta a 0.1 e a 10: come cambia la velocita' dello
#    spostamento e il rischio di toccare il resto del modello?
# 2. (medio) Inverti le preferenze (preferisci 'giovane'): il modello si
#    sposta simmetricamente? Il riferimento e' lo stesso: cosa cambia?
# 3. (sfida) Rimuovi il riferimento dalla loss (usa solo lp_c - lp_r):
#    dopo molti passi, cosa succede alla distribuzione sugli ALTRI token?
#    Hai appena osservato il motivo per cui l'ancora esiste.
# ==============================================================================
