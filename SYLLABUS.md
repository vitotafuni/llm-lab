# Corso: il mondo LLM da zero, costruendolo

Un corso pratico in 30 lezioni per capire i Large Language Model
COSTRUENDOLI: ogni concetto e' un file Python eseguibile, in puro NumPy,
piccolo abbastanza da leggerlo tutto e grande abbastanza da mostrare i
fenomeni veri (concetti emergenti, forgetting, quantizzazione, harness...).

## A chi si rivolge
A chi sa programmare in Python (basi di NumPy aiutano) e vuole capire gli
LLM dall'interno, senza framework che nascondono i meccanismi. Le formule
arrivano solo dove servono e sono spiegate nell'intestazione di ogni lezione.

## Come e' fatto
- Ogni lezione = un file `.py`: intestazione didattica autosufficiente,
  codice commentato, output con "lettura" dei risultati, ESERCIZI finali
  (base/medio/sfida). Le tracce di soluzione sono in `SOLUZIONI.md`.
- `lib/` contiene il codice condiviso (corpus, tokenizzazione, il modello
  con attention come classe). `GLOSSARIO.md` raccoglie i termini.
- Ogni lezione si esegue da sola: `python3 lezioneXX_nome.py`

## Il percorso

### Modulo 1 — Fondamenti: come nasce (e come parla) un modello
| # | Lezione | Cosa impari |
|---|---|---|
| 1.1 | modello_base | Token, embedding, pesi, gradient descent. I concetti EMERGONO: re-uomo+donna~regina. |
| 1.2 | contesto | Predire guardando piu' parole; perche' la media non basta. |
| 1.3 | attention | Query/Key/Value: il modello impara DOVE guardare. |
| 1.4 | transformer | Multi-head, posizione, feed-forward, residui. Bonus: il gradient check (con la storia di un bug vero). |
| 1.5 | bpe | Tokenizzazione a sottoparole: vocabolario chiuso che copre l'infinito. E perche' i LLM contano male le lettere. |
| 1.6 | sampling | Temperatura, top-k, top-p; perche' le risposte cambiano. Perplexity = exp(loss). |

### Modulo 2 — Aggiungere conoscenza (continual learning)
| # | Lezione | Cosa impari |
|---|---|---|
| 2.1 | editing | Modifica chirurgica dei pesi (ROME-like) e il suo collaterale. |
| 2.2 | lora | Adapter a rango basso; il forgetting che ritorna e il rehearsal che lo cura. |
| 2.3 | memoria_esterna | La conoscenza FUORI dai pesi (radice del RAG). |
| 2.4 | forgetting | Il confronto coi numeri: l'ingenuo impara il nuovo e dimentica il vecchio. |
| 2.5 | memit | L'editing che protegge i fatti vecchi (vincoli + covarianza come scudo). |
| 2.6 | benchmark | Lo stress test: nessun metodo vince ovunque, esistono trade-off. |
| 2.7 | token_nuovi | Parole mai viste: espandere E e W; init casuale vs intelligente. |
| 2.8 | embeddings | Il testo intero come UN vettore: pooling, coseno, anisotropia, training contrastivo (InfoNCE). Chiude il cerchio del RAG (lezione 2.3). |

### Modulo 3 — Da modello ad assistente
| # | Lezione | Cosa impari |
|---|---|---|
| 3.1 | sft | Perche' ChatGPT risponde invece di completare: stessi meccanismi, dati a dialogo (chat template). |
| 3.2 | dpo | Imparare dalle PREFERENZE senza risposte d'oro; il riferimento come ancora (RLHF -> DPO). |
| 3.3 | harness | Stesso modello, harness diversi, risultati diversi: da 3/8 a 8/8 senza toccare un peso. Prestazione = modello x harness. |

### Modulo 4 — Inferenza: far girare i modelli
| # | Lezione | Cosa impari |
|---|---|---|
| 4.1 | conti_memoria | Perche' un 200B non entra in RAM; bonus: le scaling laws (Chinchilla). |
| 4.2 | ptq | Quantizzare senza riaddestrare; perche' "lossless a 2 bit" e' impossibile. |
| 4.3 | qat | Allenare ALLA limitazione (fake-quant + STE): a 2 bit, loss quasi da fp. |
| 4.4 | livelli | A parita' di bit conta DOVE metti i livelli: uniforme vs k-means vs vettoriale. |
| 4.5 | cpu_gpu | In generazione conta la BANDA, non i core. Dove la CPU basta davvero. |
| 4.6 | kv_cache | Da quadratico a lineare; e perche' i contesti lunghi mangiano memoria. |
| 4.7 | distillazione | La quarta via alla compressione: un modello piccolo impara a IMITARE uno grande. La dark knowledge e la temperatura (lezione 1.6). |
| 4.8 | moe | Mixture of Experts: come un 284B gira su un portatile. Calcolo sparso, memoria densa; il pomello top-k; gli esperti si specializzano — ma per struttura, non per tema. |

### Modulo 5 — La frontiera
| # | Lezione | Cosa impari |
|---|---|---|
| 5.1 | stato_arte (lettura) | La mappa della ricerca reale: ogni idea del corso col suo nome vero. |
| 5.2 | quant_aware_editing | Progetto finale: un prototipo su un problema APERTO, con scoperte e limiti onesti. |
| 5.3 | steering | Pilotare il comportamento dalle ATTIVAZIONI: una direzione sommata a ctx. Reversibile, dosabile; il confronto con l'editing (lezione 2.1). Rischio alto, esito verificato. |

### Modulo 6 — Il ponte verso la realtà (richiede PyTorch)
| # | Lezione | Cosa impari |
|---|---|---|
| 6.1 | ponte_pytorch | Stessa matematica, motore nuovo: il modello del laboratorio in PyTorch, con verifica di equivalenza numerica. loss.backward() = la classe T della lezione 1.4, industriale. |
| 6.2 | il_tuo_llm | Il trainer completo: MiniGPT configurabile, smoke test sul corpus giocattolo, modalità vera su qualunque corpus (TinyStories, Wikipedia, i tuoi testi). Con il "piano di volo" dei costi (lezione 4.1). |

Unica eccezione al patto solo-NumPy, dichiarata: `pip install torch`
(o `pip install -r requirements-ponte.txt`). I moduli 1–5 non ne hanno bisogno.

## Come studiarlo
1. Leggi l'intestazione (autosufficiente), 2. esegui e leggi l'output con la
sua "lettura", 3. modifica e rompi le cose, 4. fai gli esercizi (tracce in
SOLUZIONI.md solo DOPO averci provato).

Ordine consigliato: sequenziale. Dipendenze minime: il modulo 1 serve a
tutti; i moduli 2 e 4 sono indipendenti tra loro; il 3 usa idee del 2
(forgetting); il 5 li intreccia tutti.

## Il filo conduttore
Quattro domande attraversano il corso:
1. Come fa un modello a "sapere"? (M1: la conoscenza emerge nei pesi.)
2. Come si aggiunge conoscenza senza distruggere la vecchia? (M2.)
3. Perche' un modello diventa un assistente, e perche' lo stesso modello
   rende diversamente in prodotti diversi? (M3: dati di dialogo, preferenze,
   e soprattutto l'harness.)
4. Come si fa girare tutto questo su hardware reale? (M4.)
La lezione 5.2 le unisce, sul confine dove finisce il noto e comincia la
ricerca.

## Nota di metodo (e di onesta')
I modelli del corso sono microscopici. I MECCANISMI sono quelli veri; le
MISURE no: un risultato sul modellino e' un'ipotesi, non una dimostrazione.
Il corso lo segnala ogni volta che conta, e la lezione 5.2 mostra come si
passa da "funziona sul giocattolo" a "piano sperimentale serio".
