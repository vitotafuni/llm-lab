# LargeLabModel

> **Un laboratorio hands-on per capire cosa c'è davvero dentro un LLM. E cosa non c'è.**

> Non un corso da leggere: un laboratorio da eseguire.
> lezioni dove ogni concetto è un esperimento che gira,
> misura un fenomeno, e a volte fallisce — con il fallimento documentato
> come materiale didattico.

**Zero framework (moduli 1–5).** Niente PyTorch, niente TensorFlow: solo
NumPy. Anche la backpropagation è scritta a mano, anche l'autograd. Ogni
riga che rende possibile un LLM è qui, leggibile. Il modulo 6 è l'unica
eccezione, dichiarata: il ponte verso PyTorch per addestrare il TUO modello
vero (`pip install torch`, vedi `requirements-ponte.txt`).

**Zero dipendenze nascoste.** `pip install numpy` e ogni lezione parte:

```bash
pip install numpy
python3 modulo01_fondamenti/lezione1_1_modello_base.py
```

**Zero fede richiesta.** Ogni affermazione del corso è verificata da un
esperimento nel codice. Il badge di CI esegue tutte le 29 lezioni eseguibili a ogni
commit: se è verde, il laboratorio funziona.

## Perché questo e non (solo) Raschka o Karpathy?

Se vuoi *costruire* un GPT, i riferimenti sono altri e sono ottimi:
[Build a LLM (From Scratch)](https://github.com/rasbt/LLMs-from-scratch) di
Sebastian Raschka e [nanochat](https://github.com/karpathy/nanochat) di
Andrej Karpathy. Questo laboratorio inizia dove loro finiscono, sul
territorio che nessuno dei due copre:

- **Modificare** un modello: model editing (ROME/MEMIT-like), il
  catastrophic forgetting misurato, LoRA, memoria esterna — con i trade-off
  quantificati in benchmark, non raccontati.
- **Comprimerlo**: quantizzazione da zero (PTQ vs QAT), perché "lossless a
  2 bit" è impossibile, dove mettere i 4 livelli, la banda di memoria come
  vero collo di bottiglia.
- **Capire l'harness**: perché lo stesso identico modello rende in modo
  completamente diverso in prodotti diversi. Dimostrato: da 3/8 a 8/8 di
  successi *senza toccare un peso*.
- **Toccare la frontiera**: il progetto finale è un prototipo su un problema
  di ricerca *aperto* (editing di modelli quantizzati restando sulla
  griglia), con le sue scoperte e i suoi limiti onesti.

E una differenza di metodo: qui si costruisce l'**esperimento**, non solo
l'artefatto. Lo stile è laboratorio, non officina.

## Il percorso

| Modulo | Lezioni | Domanda a cui risponde |
|---|---|---|
| **1 — Fondamenti** | 1.1–1.6 | Come fa un modello a "sapere"? (token, embedding, attention, Transformer, BPE, sampling) |
| **2 — Conoscenza** | 2.1–2.8 | Come si aggiunge conoscenza senza distruggere la vecchia? (editing, LoRA, RAG, forgetting, MEMIT, embeddings) |
| **3 — Assistente** | 3.1–3.3 | Perché ChatGPT risponde invece di completare? E perché lo stesso modello rende diverso in prodotti diversi? (SFT, DPO, harness) |
| **4 — Inferenza** | 4.1–4.8 | Come gira tutto questo su hardware vero? (memoria, quantizzazione, QAT, banda, KV-cache, distillazione, MoE) |
| **5 — Frontiera** | 5.1–5.3 | Dove finisce il noto e comincia la ricerca? (stato dell'arte, quant-aware editing, steering) |
| **6 — Il ponte** | 6.1–6.2 | Come si passa dal laboratorio a un LLM vero, tuo, senza vincoli? (PyTorch, scaling, il trainer completo) |

Il programma dettagliato è in [SYLLABUS.md](SYLLABUS.md). I termini in
[GLOSSARIO.md](GLOSSARIO.md). Ogni lezione ha esercizi (base/medio/sfida);
le tracce di soluzione in [SOLUZIONI.md](SOLUZIONI.md) — da aprire solo
dopo averci provato.

## Come studiarlo

1. Leggi l'intestazione della lezione (è autosufficiente).
2. Eseguila e leggi l'output insieme alla sua "lettura".
3. Rompi le cose: cambia i parametri e osserva.
4. Fai gli esercizi.

I modelli sono microscopici (centinaia di parametri) *di proposito*: i
meccanismi sono quelli veri, le misure no. Un risultato sul modellino è
un'ipotesi, non una dimostrazione — e il corso lo segnala ogni volta che
conta. La lezione 5.2 mostra come si passa da "funziona sul giocattolo" a
"piano sperimentale serio".

## La pedagogia del fallimento

Questo laboratorio documenta anche i suoi errori, perché sono il materiale
didattico più raro: il bug del backward trovato col gradient check
(lezione 1.4), il gradiente DPO col segno sbagliato, il crollo 0/6 della
quantizzazione a 2 bit poi risolto con la ri-calibrazione selettiva
(lezione 5.2). Mostrare solo il codice che funziona è mostrare metà del
mestiere.

## Contribuire

Issue e PR benvenute — vedi [CONTRIBUTING.md](CONTRIBUTING.md). Le regole
d'oro: ogni lezione deve girare da sola con solo NumPy, ogni affermazione
deve avere il suo esperimento, e i fallimenti istruttivi si documentano,
non si nascondono.

## Trasparenza

Questo materiale è nato da un percorso di apprendimento condotto in dialogo
con LLM: le lezioni sono state progettate, scritte, eseguite
e corrette iterativamente in quella collaborazione, e poi verificate con
regressione automatica. Possono contenere errori: segnalarli con una issue
è il modo migliore per migliorare il laboratorio. I riferimenti alla
letteratura (lezione 5.1) riportano lo stato della ricerca al momento della
scrittura e vanno verificati sulle fonti primarie.

## Topic GitHub suggeriti

`llm` `language-model` `from-scratch` `numpy` `pytorch` `educational`
`italian` `deep-learning` `transformer` `quantization` `model-editing`
`hands-on` `laboratorio`

## Licenza

Codice: MIT. Testi delle lezioni e documenti: CC BY 4.0.
Vedi [LICENSE](LICENSE).
