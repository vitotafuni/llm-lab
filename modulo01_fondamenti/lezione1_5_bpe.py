"""
==============================================================================
 LEZIONE 1.5 — TOKENIZZAZIONE A SOTTOPAROLE (BPE da zero)
==============================================================================

LA SEMPLIFICAZIONE CHE FINALMENTE TOGLIAMO
------------------------------------------
Finora: 1 parola = 1 token. Comodo, ma i modelli veri NON fanno cosi', per
due ragioni:
  1) VOCABOLARIO INFINITO: le parole possibili sono infinite (nomi propri,
     errori di battitura, neologismi, altre lingue). Un vocabolario di
     parole intere non puo' coprirle tutte.
  2) PAROLE RARE: una parola vista 2 volte nel training ha un embedding
     pessimo. Ma i suoi PEZZI ("sotto-parole") sono frequentissimi.

LA SOLUZIONE: BYTE-PAIR ENCODING (BPE)
--------------------------------------
L'algoritmo e' di un'eleganza sorprendente:
  1) parti dai CARATTERI (vocabolario minimo, copre tutto per costruzione);
  2) trova la COPPIA di simboli adiacenti piu' frequente nel corpus;
  3) FONDILA in un simbolo nuovo e aggiungilo al vocabolario;
  4) ripeti fino alla dimensione di vocabolario desiderata.

Le fusioni frequenti diventano token ("re", "gin", "ipe"...); le parole
comuni finiscono per essere un token unico; quelle rare o MAI VISTE si
spezzano in pezzi noti. Il vocabolario e' CHIUSO ma copre l'INFINITO.

E' il motivo per cui (lezione 2.7) spesso NON serve aggiungere token nuovi
a un modello: "sovrani" mai visto diventa ["sovran","i"] o simili, pezzi
gia' noti. E spiega anche stranezze reali dei LLM: perche' contano male le
lettere nelle parole (vedono token, non caratteri!), perche' i numeri
lunghi li confondono, perche' lingue diverse costano numeri diversi di
token.

COSA FA QUESTO FILE
-------------------
Implementa BPE in ~40 righe, lo addestra sul nostro corpus, mostra le
fusioni una per una, e poi tokenizza una parola MAI VISTA con i pezzi
imparati. Niente magia: solo conteggi e fusioni.
==============================================================================
"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from collections import Counter
from comune import FRASI


def addestra_bpe(frasi, n_fusioni=30):
    """Impara le regole di fusione BPE dal corpus.
    Rappresentiamo ogni parola come lista di simboli, con '</w>' a fine
    parola (cosi' 're' a fine parola e 're' dentro 'regno' sono distinti)."""
    # frequenza di ogni parola nel corpus
    freq_parole = Counter(" ".join(frasi).split())
    # ogni parola -> tupla di simboli iniziali (caratteri + fine-parola)
    parole = {tuple(list(p) + ["</w>"]): f for p, f in freq_parole.items()}

    fusioni = []                       # lista ordinata di regole (a, b) -> ab
    for _ in range(n_fusioni):
        # 1) conta tutte le coppie adiacenti, pesate per frequenza parola
        coppie = Counter()
        for simboli, f in parole.items():
            for a, b in zip(simboli[:-1], simboli[1:]):
                coppie[(a, b)] += f
        if not coppie:
            break
        # 2) la coppia piu' frequente
        (a, b), _ = coppie.most_common(1)[0]
        fusioni.append((a, b))
        # 3) fondila ovunque
        nuove = {}
        for simboli, f in parole.items():
            out, i = [], 0
            while i < len(simboli):
                if i < len(simboli) - 1 and simboli[i] == a and simboli[i+1] == b:
                    out.append(a + b); i += 2
                else:
                    out.append(simboli[i]); i += 1
            nuove[tuple(out)] = f
        parole = nuove
    return fusioni


def tokenizza_bpe(parola, fusioni):
    """Applica le regole di fusione (nell'ordine imparato) a una parola
    QUALSIASI, anche mai vista: parte dai caratteri e fonde dove puo'."""
    simboli = list(parola) + ["</w>"]
    for a, b in fusioni:
        out, i = [], 0
        while i < len(simboli):
            if i < len(simboli) - 1 and simboli[i] == a and simboli[i+1] == b:
                out.append(a + b); i += 2
            else:
                out.append(simboli[i]); i += 1
        simboli = out
    return simboli


if __name__ == "__main__":
    fusioni = addestra_bpe(FRASI, n_fusioni=30)

    print("--- LE PRIME 15 FUSIONI IMPARATE (in ordine) ---")
    for i, (a, b) in enumerate(fusioni[:15], 1):
        print(f"  {i:2d}. '{a}' + '{b}'  ->  '{a+b}'")
    print("  Nota: le fusioni frequenti diventano 'pezzi' sempre piu' grandi.")

    print("\n--- TOKENIZZAZIONE DI PAROLE DEL CORPUS ---")
    for p in ["re", "regina", "principessa"]:
        print(f"  {p:14s} -> {tokenizza_bpe(p, fusioni)}")

    print("\n--- IL PUNTO CHIAVE: PAROLE MAI VISTE ---")
    for p in ["sovrani", "reggente", "regnante", "xyzw"]:
        print(f"  {p:14s} -> {tokenizza_bpe(p, fusioni)}")
    print("\n  Parole MAI viste nel corpus vengono spezzate in pezzi noti:")
    print("  il vocabolario e' CHIUSO ma copre qualunque stringa. Anche 'xyzw'")
    print("  e' rappresentabile (ricade sui singoli caratteri).")

    print("\n--- PERCHE' I LLM 'contano male le lettere' ---")
    print("  Il modello non vede 'regina' come r-e-g-i-n-a: vede i suoi token.")
    print("  Chiedergli quante 'g' contiene e' chiedere qualcosa che non e'")
    print("  nella sua rappresentazione d'ingresso. Ora sai il perche'.")


# ==============================================================================
# ESERCIZI
# ==============================================================================
# 1. (base) Aumenta n_fusioni a 100: quante parole del corpus diventano un
#    token UNICO? Cosa succede al numero medio di token per parola?
# 2. (medio) Aggiungi al corpus 10 frasi con parole lunghe e composte
#    (es. 'guardaboschi'): il BPE impara pezzi 'morfologici' sensati?
# 3. (sfida) Collega BPE alla lezione 1.1: sostituisci la tokenizzazione a
#    parole con quella BPE nel modello base e riaddestra. Il vocabolario si
#    riduce? La loss cambia? (Attenzione: servono piu' passi, le sequenze
#    si allungano.)
# ==============================================================================
