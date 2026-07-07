# Glossario del corso

Termini nell'ordine (circa) in cui li incontri. In corsivo il nome inglese,
che e' quello che troverai ovunque nella letteratura.

## Fondamenti (modulo 1)
- **Token**: l'unita' minima di testo per il modello (parola, sottoparola o carattere).
- **Tokenizzazione** (*tokenization*): la conversione testo -> sequenza di token/numeri.
- **BPE** (*Byte-Pair Encoding*): algoritmo che costruisce token di sottoparole fondendo le coppie piu' frequenti (lezione 05).
- **Vocabolario** (*vocabulary*): l'insieme chiuso dei token che il modello conosce; V = la sua dimensione.
- **Embedding**: il vettore di D numeri che rappresenta un token; la riga della matrice E.
- **Pesi / parametri** (*weights/parameters*): tutti i numeri appresi dal modello (E, W, matrici di attention...).
- **Logits**: i punteggi grezzi (non normalizzati) prodotti dal modello per ogni token, prima del softmax.
- **Softmax**: la funzione che trasforma i logits in probabilita' che sommano a 1.
- **Next-token prediction**: l'obiettivo di addestramento: predire il token successivo dato il contesto.
- **Loss / cross-entropy**: la misura dell'errore; quanto la probabilita' data al token giusto e' lontana da 1.
- **Gradient descent**: l'algoritmo che sposta i pesi nella direzione che riduce la loss.
- **Gradiente** (*gradient*): la direzione (e intensita') in cui la loss cambia rispetto a ciascun peso.
- **Backpropagation / backward**: il calcolo dei gradienti all'indietro attraverso la rete.
- **Learning rate (lr)**: quanto grande e' il passo di ogni aggiornamento dei pesi.
- **Contesto** (*context*): i token che il modello vede per fare la predizione; la sua "finestra".
- **Attention**: il meccanismo con cui il modello decide QUANTO pesare ogni token del contesto (lezione 03).
- **Query / Key / Value (Q,K,V)**: i tre ruoli in cui ogni token viene proiettato nell'attention.
- **Multi-head**: piu' attention in parallelo, ognuna su un sottospazio.
- **Embedding di posizione** (*positional embedding*): il vettore che dice al modello DOVE sta un token.
- **Feed-forward (FFN/MLP)**: la rete a 2 strati dentro ogni blocco Transformer; dove vive gran parte della conoscenza.
- **Residuo** (*residual connection*): il "+x" che avvolge ogni sotto-blocco e permette reti profonde.
- **Layer norm**: la normalizzazione che stabilizza i valori tra i blocchi.
- **Transformer**: l'architettura (attention + FFN + residui + posizione) di GPT/Claude (lezione 04).
- **Gradient check**: verifica del backward confrontando gradiente analitico e numerico (lezione 04).
- **Sampling / campionamento**: come si sceglie il prossimo token dalla distribuzione (lezione 06).
- **Temperatura**: il pomello che appuntisce (T<1) o appiattisce (T>1) la distribuzione.
- **Top-k / Top-p (nucleus)**: strategie che limitano il campionamento ai token piu' probabili.
- **Greedy**: scegliere sempre il token piu' probabile (argmax).
- **Perplexity (PPL)**: exp(loss); "tra quanti token il modello e' mediamente indeciso".

## Conoscenza e apprendimento continuo (modulo 2)
- **Continual learning**: aggiungere conoscenza nel tempo PRESERVANDO quella vecchia.
- **Catastrophic forgetting**: il fenomeno per cui addestrare sul nuovo distrugge il vecchio (lezione 10).
- **Rehearsal**: il rimedio classico: mescolare dati nuovi e un campione dei vecchi.
- **Model editing**: modificare UN fatto intervenendo direttamente sui pesi (lezione 07).
- **ROME / MEMIT**: metodi reali di editing; MEMIT protegge i fatti vecchi con vincoli (lezione 11).
- **Rango** (*rank*): la "dimensione effettiva" di una matrice; un update di rango 1 e' un prodotto esterno.
- **LoRA** (*Low-Rank Adaptation*): adapter a rango basso addestrato accanto ai pesi congelati (lezione 08).
- **Adapter**: parametri aggiuntivi addestrabili che affiancano il modello senza toccarlo.
- **RAG** (*Retrieval-Augmented Generation*): recuperare conoscenza da un archivio esterno al momento della risposta (radice: lezione 09).
- **kNN**: ricerca dei vicini piu' prossimi; qui usata per recuperare fatti dalla memoria esterna.
- **Chiave/valore associativo**: il modo di vedere le matrici come memorie che mappano rappresentazioni su output.

## Da modello ad assistente (modulo 3)
- **Pre-training**: l'addestramento massivo su testo generico; da' la CONOSCENZA.
- **Fine-tuning**: continuare l'addestramento su dati specifici.
- **SFT** (*Supervised Fine-Tuning*): fine-tuning su dialoghi formattati; da' la FORMA di assistente (lezione 14).
- **Chat template**: i token speciali che incorniciano i turni (i nostri <q>/<a>; i veri <|user|>...).
- **RLHF**: apprendimento per rinforzo da feedback umano: preferenze -> reward model -> RL.
- **Reward model**: il modello che impara a prevedere il giudizio umano sulle risposte.
- **DPO** (*Direct Preference Optimization*): ottimizza le preferenze direttamente, senza reward model ne' RL (lezione 15).
- **Modello di riferimento** (*reference model*): la copia congelata che ancora il DPO/RLHF (evita il reward hacking).
- **Harness / scaffold**: TUTTO cio' che sta attorno al modello: system prompt, tool, loop agentico, verifica, gestione del contesto (lezione 16).
- **System prompt**: le istruzioni invisibili che incorniciano ogni richiesta dell'utente.
- **Tool**: azioni esterne che l'harness mette a disposizione (eseguire codice, cercare, leggere file).
- **Loop agentico**: pianifica -> agisci -> osserva -> correggi, iterato.
- **Best-of-N**: generare N candidati e scegliere il migliore secondo un criterio/validatore.

## Inferenza ed efficienza (modulo 4)
- **Inferenza** (*inference*): usare il modello addestrato (in contrapposizione al training).
- **fp32/fp16/int8/int4/int2**: formati numerici; quanti byte occupa ogni peso (4/2/1/0.5/0.25).
- **Quantizzazione** (*quantization*): rappresentare i pesi con meno bit.
- **PTQ** (*Post-Training Quantization*): quantizzare DOPO l'addestramento, senza rifarlo (lezione 18).
- **Calibrazione**: i pochi esempi usati dalla PTQ per minimizzare l'errore sull'uscita.
- **GPTQ**: PTQ che compensa l'errore di ogni peso aggiustando gli altri (via Hessiana).
- **QAT** (*Quantization-Aware Training*): addestrare GIA' con la quantizzazione simulata (lezione 19).
- **STE** (*Straight-Through Estimator*): il trucco che fa passare il gradiente attraverso l'arrotondamento.
- **Per-canale / per-gruppo**: una scala di quantizzazione per colonna/blocco invece che per l'intero tensore.
- **Quantizzazione vettoriale**: quantizzare GRUPPI di pesi su prototipi multidimensionali (lezione 20).
- **Scala / griglia**: il passo e l'insieme dei valori rappresentabili a k bit.
- **Banda di memoria** (*memory bandwidth*): quanti byte/secondo si spostano dalla RAM; il collo di bottiglia della generazione (lezione 21).
- **Memory-bound / compute-bound**: limitato dai dati vs limitato dal calcolo.
- **KV-cache**: la memoria di K e V gia' calcolati; rende la generazione lineare invece che quadratica (lezione 22).
- **Scaling laws**: le leggi che legano qualita', parametri, dati e calcolo (Chinchilla: ~20 token per parametro).

## Frontiera (modulo 5)
- **Baseline**: il metodo di confronto contro cui si misura una proposta.
- **Benchmark**: dataset + metriche standard per confrontare metodi (es. CounterFact per l'editing).
- **Ablation**: togliere un pezzo del metodo per misurarne il contributo.
- **Stato dell'arte** (*state of the art, SOTA*): il miglior risultato pubblicato su un problema.
