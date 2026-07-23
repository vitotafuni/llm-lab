"""
==============================================================================
 LEZIONE 4.7 — DISTILLAZIONE: un modello che insegna a un altro
==============================================================================

LA QUARTA VIA ALLA COMPRESSIONE
-------------------------------
Il modulo 4 ha comrpesso i pesi in tre modi: PTQ (lezione 4.2), QAT (lezione
19), quantizzazione vettoriale (lezione 4.4). La distillazione e' diversa: NON
tocca i pesi di un modello grande, ne addestra uno PICCOLO a IMITARLO. Il
prodotto finale non e' il grande compresso, e' un modello nuovo e piu' leggero
che ha "studiato" sul grande.

LA DARK KNOWLEDGE (il cuore della lezione)
------------------------------------------
Perche' imitare il maestro dovrebbe battere l'addestramento normale? Perche'
l'etichetta secca porta poca informazione:
   one-hot("regno") = [0, 0, 1, 0, 0, ...]   -> "la risposta e' 'regno', punto"
La distribuzione del maestro ne porta molta di piu':
   maestro         = [regno 0.7, castello 0.2, trono 0.05, cavallo 0.001, ...]
                                                          ^^^^^^^^^^^^^^^^^^^
   dice anche QUALI risposte sbagliate erano plausibili (castello, trono) e
   quali assurde (cavallo). Cioe' la STRUTTURA del problema. Questa e' la
   "dark knowledge": informazione che c'e' nella distribuzione ma non
   nell'etichetta. Lo studente impara di piu' per esempio, e quindi puo'
   essere piu' piccolo a parita' di qualita'.

L'AGGANCIO ALLA LEZIONE 1.6 (temperatura)
----------------------------------------
La coda della distribuzione (castello 0.2, trono 0.05) e' la parte piu'
istruttiva, ma anche la piu' schiacciata. La temperatura T>1 — la stessa della
lezione 1.6, li' usata per generare — qui serve ad AMMORBIDIRE il maestro e
rendere visibile la coda:  soft = softmax(logits_maestro / T).

LA LOSS DI DISTILLAZIONE
------------------------
E' la solita cross-entropy del repo, con UNA differenza: al posto del one-hot
il bersaglio e' la distribuzione (morbida) del maestro. Il gradiente sui
logits dello studente e' identico nella forma:
   dlogits = probs_studente - target                 (poi / N)
dove target = alfa * soft_maestro(T) + (1 - alfa) * one_hot. Con alfa=1 puro
soft, alfa=0 addestramento normale. Nient'altro cambia nel backward.

COSA FA QUESTO FILE
-------------------
Addestra un MAESTRO (D=32), poi due studenti (D=8): uno sulle etichette secche,
uno sui soft target del maestro a T in {1,2,4}. Misura parametri, perplexity,
accuratezza sulle sonde, entropia del maestro (i bit di dark knowledge) e
accordo studente-maestro. Include l'ablation: distillare da un maestro della
STESSA taglia (D=8 -> D=8), per isolare se il guadagno viene dalla taglia del
maestro o dalla morbidezza del target.
==============================================================================
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from comune import Vocabolario, costruisci_esempi, softmax
from corpus_ricco import FRASI_RICCHE, FATTI_VECCHI
from modello import ModelloAttention


# --- logit e distribuzioni del modello -------------------------------------
def logits_modello(m, X):
    """I punteggi grezzi ctx @ W (prima del softmax): servono per applicarci
    la temperatura, come in lezione 1.6."""
    ctx, _ = m.contesto(X)
    return ctx @ m.W


def soft_target(m_maestro, X, T):
    """La distribuzione del maestro ammorbidita a temperatura T."""
    return softmax(logits_modello(m_maestro, X) / T)


# --- training su un bersaglio qualsiasi (hard o soft) ----------------------
def train_su_target(m, X, target, passi=4000, lr=0.5):
    """Stesso backward di ModelloAttention.train (lezione 1.4), ma il bersaglio
    e' una distribuzione (N,V) invece del one-hot. Cosi' l'UNICA differenza tra
    'studente da solo' e 'studente distillato' e' il target: l'ottimizzatore,
    i passi e il learning rate sono identici -> il confronto e' pulito."""
    N = len(X)
    D = m.D
    for _ in range(passi + 1):
        probs, ctx, (emb, q, k, v) = m.forward(X)
        dlogits = (probs - target) / N
        dW = ctx.T @ dlogits
        dctx = dlogits @ m.W.T

        attn = softmax(np.einsum('nd,ncd->nc',
                                 emb[:, -1, :] @ m.Wq, k) / np.sqrt(D))
        dattn = np.einsum('nd,ncd->nc', dctx, v)
        dv = np.einsum('nc,nd->ncd', attn, dctx)
        dpunt = attn * (dattn - (dattn * attn).sum(axis=1, keepdims=True))
        dpunt /= np.sqrt(D)
        dq = np.einsum('nc,ncd->nd', dpunt, k)
        dk = np.einsum('nc,nd->ncd', dpunt, q)
        dWq = emb[:, -1, :].T @ dq
        dWk = np.einsum('ncd,nce->de', emb, dk)
        dWv = np.einsum('ncd,nce->de', emb, dv)
        demb = np.zeros_like(emb)
        demb += dk @ m.Wk.T
        demb += dv @ m.Wv.T
        demb[:, -1, :] += dq @ m.Wq.T

        m.W -= lr * dW
        m.Wq -= lr * dWq; m.Wk -= lr * dWk; m.Wv -= lr * dWv
        np.add.at(m.E, X, -lr * demb)
    return m


def one_hot(Y, V):
    t = np.zeros((len(Y), V)); t[np.arange(len(Y)), Y] = 1.0
    return t


# --- misure -----------------------------------------------------------------
def n_parametri(m):
    return m.E.size + m.Wq.size + m.Wk.size + m.Wv.size + m.W.size


def perplexity(m, X, Y):
    probs, _, _ = m.forward(X)
    loss = -np.log(probs[np.arange(len(X)), Y] + 1e-9).mean()
    return float(np.exp(loss)), float(loss)


def accuratezza_sonde(m, vocab, sonde):
    ok = 0
    for ctx, atteso in sonde:
        ids = m._ctx_ids(ctx)
        probs, _, _ = m.forward(np.array([ids]))
        ok += (vocab.id2tok[int(np.argmax(probs[0]))] == atteso)
    return ok, len(sonde)


def entropia_bit(probs):
    """Entropia media (bit) delle distribuzioni: 0 = one-hot (nessuna dark
    knowledge), > 0 = c'e' struttura nella coda da imparare."""
    return float(-(probs * np.log2(probs + 1e-12)).sum(axis=1).mean())


def accordo(m_a, m_b, X):
    """Frazione di posizioni in cui i due modelli predicono lo STESSO token
    (non 'e' giusto', ma 'imita')."""
    pa, _, _ = m_a.forward(X)
    pb, _, _ = m_b.forward(X)
    return float((np.argmax(pa, axis=1) == np.argmax(pb, axis=1)).mean())


if __name__ == "__main__":
    vocab = Vocabolario(FRASI_RICCHE)
    C, V = 4, vocab.V
    X, Y = costruisci_esempi(FRASI_RICCHE, vocab, C)
    # sonde: i fatti testabili del corpus ricco che usano solo token noti
    sonde = [(c, a) for c, a in FATTI_VECCHI if a in vocab.tok2id]

    # --- il MAESTRO (grande, addestrato a fondo) ---------------------------
    print("--- addestro il MAESTRO (D=32) ---")
    maestro = ModelloAttention(vocab, C=C, D=32, seed=1)
    train_su_target(maestro, X, one_hot(Y, V), passi=6000)

    # PRIMA di tutto: quanta dark knowledge c'e'? (nota di rischio del draft)
    probs_maestro_T1 = softmax(logits_modello(maestro, X))
    H = entropia_bit(probs_maestro_T1)
    print(f"    entropia media del maestro (T=1): {H:.3f} bit/esempio")
    print("    (se ~0 il maestro e' quasi-deterministico e i soft target non")
    print("     porterebbero informazione extra: qui serve che sia > 0.)")

    # --- lo STUDENTE DA SOLO (piccolo, etichette secche) -------------------
    studente_solo = ModelloAttention(vocab, C=C, D=8, seed=2)
    train_su_target(studente_solo, X, one_hot(Y, V), passi=4000)

    # --- gli STUDENTI DISTILLATI (piccoli, soft target del maestro) --------
    studenti_dist = {}
    for T in [1, 2, 4]:
        s = ModelloAttention(vocab, C=C, D=8, seed=2)   # stesso init dello 'solo'
        train_su_target(s, X, soft_target(maestro, X, T), passi=4000)
        studenti_dist[T] = s

    # --- tabella dei risultati ---------------------------------------------
    print(f"\n{'modello':>22} | {'param':>6} | {'loss':>6} | {'PPL':>6} | "
          f"{'sonde':>6} | {'accordo':>7}")
    print("-" * 70)

    def riga(nome, m):
        p = n_parametri(m)
        ppl, loss = perplexity(m, X, Y)
        ok, tot = accuratezza_sonde(m, vocab, sonde)
        acc = accordo(m, maestro, X)
        print(f"{nome:>22} | {p:>6} | {loss:>6.3f} | {ppl:>6.2f} | "
              f"{ok:>2}/{tot:<3} | {acc:>6.2f}")

    riga("maestro (D=32)", maestro)
    riga("studente solo (D=8)", studente_solo)
    for T in [1, 2, 4]:
        riga(f"distillato T={T} (D=8)", studenti_dist[T])

    # --- ablation: maestro della STESSA taglia (D=8 -> D=8) ----------------
    print("\n--- ABLATION: distillare da un maestro della STESSA taglia ---")
    print("Se lo studente migliora comunque, il guadagno NON viene dalla taglia")
    print("del maestro ma dalla morbidezza del target.")
    maestro_piccolo = ModelloAttention(vocab, C=C, D=8, seed=1)
    train_su_target(maestro_piccolo, X, one_hot(Y, V), passi=6000)
    stessa_taglia = ModelloAttention(vocab, C=C, D=8, seed=2)
    train_su_target(stessa_taglia, X, soft_target(maestro_piccolo, X, 2), passi=4000)
    ppl_solo, _ = perplexity(studente_solo, X, Y)
    ppl_st, _ = perplexity(stessa_taglia, X, Y)
    ok_solo, tot = accuratezza_sonde(studente_solo, vocab, sonde)
    ok_st, _ = accuratezza_sonde(stessa_taglia, vocab, sonde)
    print(f"    studente solo (D=8)          : PPL {ppl_solo:.2f}  sonde {ok_solo}/{tot}")
    print(f"    distillato D=8<-D=8 (T=2)     : PPL {ppl_st:.2f}  sonde {ok_st}/{tot}")

    # --- lettura ------------------------------------------------------------
    print("\nLettura:")
    print(" - l'entropia del maestro > 0 e' la 'dark knowledge': i bit in piu'")
    print("   che un soft target porta rispetto a un one-hot (entropia 0).")
    print(" - lo studente distillato imita il maestro (accordo alto) e a parita'")
    print("   di parametri tende a battere lo studente addestrato da solo.")
    print(" - T controlla quanto si scopre la coda: troppo alto appiattisce e")
    print("   confonde, troppo basso nasconde la dark knowledge (vedi esercizi).")
    print(" - l'ablation isola la causa: se D=8<-D=8 migliora comunque, il")
    print("   merito e' del target morbido, non della taglia del maestro.")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# Prova a risolverli modificando questo file (o una copia). Le soluzioni non
# sono fornite: l'obiettivo e' sperimentare e osservare i numeri.
#
# 1. (base) Porta T a 10: la distribuzione del maestro diventa quasi uniforme.
#    Lo studente peggiora? Trova la T migliore e spiega il trade-off tra
#    'scoprire la coda' e 'annegare il segnale'.
# 2. (medio) Distilla da un maestro QUANTIZZATO a 4 bit (riusa quantizza() della
#    lezione 4.2 sui pesi del maestro): la conoscenza sopravvive al doppio
#    passaggio compressione + distillazione?
# 3. (sfida) Distillazione sequenziale (D=32 -> D=16 -> D=8) contro diretta
#    (D=32 -> D=8): il passaggio intermedio aiuta? E' il 'teacher assistant'
#    della letteratura.
# ==============================================================================
