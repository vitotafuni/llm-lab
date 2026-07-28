# Glossario del corso

Termini nell'ordine (circa) in cui li incontri. In corsivo il nome inglese,
che e' quello che troverai ovunque nella letteratura.

- **Token**: l'unita' minima di testo per il modello (parola, sottoparola o carattere).
- **Tokenizzazione** (*tokenization*): la conversione testo -> sequenza di token/numeri.
- **BPE** (*Byte-Pair Encoding*): algoritmo che costruisce token di sottoparole fondendo le coppie piu' frequenti (lezione 1.5).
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
- **Attention**: il meccanismo con cui il modello decide QUANTO pesare ogni token del contesto (lezione 1.3).
- **Query / Key / Value (Q,K,V)**: i tre ruoli in cui ogni token viene proiettato nell'attention.
- **Multi-head**: piu' attention in parallelo, ognuna su un sottospazio.
- **Embedding di posizione** (*positional embedding*): il vettore che dice al modello DOVE sta un token.
- **Feed-forward (FFN/MLP)**: la rete a 2 strati dentro ogni blocco Transformer; dove vive gran parte della conoscenza.
- **Residuo** (*residual connection*): il "+x" che avvolge ogni sotto-blocco e permette reti profonde.
- **Layer norm**: la normalizzazione che stabilizza i valori tra i blocchi.
- **Transformer**: l'architettura (attention + FFN + residui + posizione) di GPT/Claude (lezione 1.4).
- **Gradient check**: verifica del backward confrontando gradiente analitico e numerico (lezione 1.4).
- **Sampling / campionamento**: come si sceglie il prossimo token dalla distribuzione (lezione 1.6).
- **Temperatura**: il pomello che appuntisce (T<1) o appiattisce (T>1) la distribuzione.
- **Top-k / Top-p (nucleus)**: strategie che limitano il campionamento ai token piu' probabili.
- **Greedy**: scegliere sempre il token piu' probabile (argmax).
- **Perplexity (PPL)**: exp(loss); "tra quanti token il modello e' mediamente indeciso".

## Conoscenza e apprendimento continuo (modulo 2)
- **Continual learning**: aggiungere conoscenza nel tempo PRESERVANDO quella vecchia.
- **Catastrophic forgetting**: il fenomeno per cui addestrare sul nuovo distrugge il vecchio (lezione 2.4).
- **Rehearsal**: il rimedio classico: mescolare dati nuovi e un campione dei vecchi.
- **Model editing**: modificare UN fatto intervenendo direttamente sui pesi (lezione 2.1).
- **ROME / MEMIT**: metodi reali di editing; MEMIT protegge i fatti vecchi con vincoli (lezione 2.5).
- **Rango** (*rank*): la "dimensione effettiva" di una matrice; un update di rango 1 e' un prodotto esterno.
- **LoRA** (*Low-Rank Adaptation*): adapter a rango basso addestrato accanto ai pesi congelati (lezione 2.2).
- **Adapter**: parametri aggiuntivi addestrabili che affiancano il modello senza toccarlo.
- **RAG** (*Retrieval-Augmented Generation*): recuperare conoscenza da un archivio esterno al momento della risposta (radice: lezione 2.3).
- **kNN**: ricerca dei vicini piu' prossimi; qui usata per recuperare fatti dalla memoria esterna.
- **Chiave/valore associativo**: il modo di vedere le matrici come memorie che mappano rappresentazioni su output.
- **Embedding di frase/documento** (*sentence embedding*): un testo intero ridotto a UN vettore; base di ricerca semantica e RAG (lezione 2.8).
- **Pooling**: come si passa da N vettori-token a UN vettore-frase (media dei token, media delle rappresentazioni, ultima posizione).
- **Similarita' coseno** (*cosine similarity*): la vicinanza come angolo (direzione) tra due vettori, indipendente dalla lunghezza.
- **Anisotropia** (*anisotropy*): il difetto per cui gli embedding grezzi di un LM puntano quasi tutti nella stessa direzione, e discriminano poco (lezione 2.8).
- **Centering**: togliere il vettore medio agli embedding; il rimedio piu' economico all'anisotropia.
- **Training contrastivo** (*contrastive learning*): avvicinare le coppie simili e allontanare le diverse; il principio di SimCSE / sentence-transformers.
- **InfoNCE**: la loss contrastiva (un softmax sulle similarita'); struttura identica alla cross-entropy, applicata alle similarita' invece che ai logits.

## Da modello ad assistente (modulo 3)
- **Pre-training**: l'addestramento massivo su testo generico; da' la CONOSCENZA.
- **Fine-tuning**: continuare l'addestramento su dati specifici.
- **SFT** (*Supervised Fine-Tuning*): fine-tuning su dialoghi formattati; da' la FORMA di assistente (lezione 3.1).
- **Chat template**: i token speciali che incorniciano i turni (i nostri <q>/<a>; i veri <|user|>...).
- **RLHF**: apprendimento per rinforzo da feedback umano: preferenze -> reward model -> RL.
- **Reward model**: il modello che impara a prevedere il giudizio umano sulle risposte.
- **DPO** (*Direct Preference Optimization*): ottimizza le preferenze direttamente, senza reward model ne' RL (lezione 3.2).
- **Modello di riferimento** (*reference model*): la copia congelata che ancora il DPO/RLHF (evita il reward hacking).
- **Harness / scaffold**: TUTTO cio' che sta attorno al modello: system prompt, tool, loop agentico, verifica, gestione del contesto (lezione 3.3).
- **System prompt**: le istruzioni invisibili che incorniciano ogni richiesta dell'utente.
- **Tool**: azioni esterne che l'harness mette a disposizione (eseguire codice, cercare, leggere file).
- **Loop agentico**: pianifica -> agisci -> osserva -> correggi, iterato.
- **Best-of-N**: generare N candidati e scegliere il migliore secondo un criterio/validatore.

## Inferenza ed efficienza (modulo 4)
- **Inferenza** (*inference*): usare il modello addestrato (in contrapposizione al training).
- **fp32/fp16/int8/int4/int2**: formati numerici; quanti byte occupa ogni peso (4/2/1/0.5/0.25).
- **Quantizzazione** (*quantization*): rappresentare i pesi con meno bit.
- **PTQ** (*Post-Training Quantization*): quantizzare DOPO l'addestramento, senza rifarlo (lezione 4.2).
- **Calibrazione**: i pochi esempi usati dalla PTQ per minimizzare l'errore sull'uscita.
- **GPTQ**: PTQ che compensa l'errore di ogni peso aggiustando gli altri (via Hessiana).
- **QAT** (*Quantization-Aware Training*): addestrare GIA' con la quantizzazione simulata (lezione 4.3).
- **STE** (*Straight-Through Estimator*): il trucco che fa passare il gradiente attraverso l'arrotondamento.
- **Per-canale / per-gruppo**: una scala di quantizzazione per colonna/blocco invece che per l'intero tensore.
- **Quantizzazione vettoriale**: quantizzare GRUPPI di pesi su prototipi multidimensionali (lezione 4.4).
- **Scala / griglia**: il passo e l'insieme dei valori rappresentabili a k bit.
- **Banda di memoria** (*memory bandwidth*): quanti byte/secondo si spostano dalla RAM; il collo di bottiglia della generazione (lezione 4.5).
- **Memory-bound / compute-bound**: limitato dai dati vs limitato dal calcolo.
- **KV-cache**: la memoria di K e V gia' calcolati; rende la generazione lineare invece che quadratica (lezione 4.6).
- **Scaling laws**: le leggi che legano qualita', parametri, dati e calcolo (Chinchilla: ~20 token per parametro).
- **Distillazione** (*knowledge distillation*): addestrare un modello piccolo (studente) a imitare la distribuzione di uno grande (maestro) (lezione 4.7).
- **Soft target**: la distribuzione (morbida) del maestro usata come bersaglio, al posto dell'etichetta secca (one-hot).
- **Dark knowledge**: l'informazione contenuta nella coda della distribuzione del maestro (quali risposte sbagliate erano plausibili), assente nel one-hot.
- **Teacher assistant**: la distillazione a tappe (maestro grande -> intermedio -> piccolo) quando il gap e' troppo ampio per un salto diretto.
- **MoE** (*Mixture of Experts*): architettura in cui una grande matrice e' sostituita da N esperti, di cui solo k lavorano per ogni token (lezione 4.8).
- **Router / gating**: la piccola rete che decide, token per token, quali esperti attivare; un suo errore manda il token all'esperto sbagliato.
- **Parametri totali vs attivi**: i primi determinano la MEMORIA (devono essere tutti residenti), i secondi il CALCOLO. Il MoE disaccoppia le due cose.
- **Top-k routing**: attivare solo i k esperti col gate piu' alto (ri-normalizzando); il pomello qualita'/costo dei MoE.
- **Esperto morto** (*dead expert*): un esperto che il router non sceglie quasi mai; capacita' sprecata.
- **Loss di bilanciamento** (*load balancing loss*): termine ausiliario che spinge il router a distribuire il carico fra gli esperti.

## Frontiera (modulo 5)
- **Baseline**: il metodo di confronto contro cui si misura una proposta.
- **Benchmark**: dataset + metriche standard per confrontare metodi (es. CounterFact per l'editing).
- **Ablation**: togliere un pezzo del metodo per misurarne il contributo.
- **Stato dell'arte** (*state of the art, SOTA*): il miglior risultato pubblicato su un problema.
- **Steering / activation steering**: pilotare il comportamento sommando una direzione alle ATTIVAZIONI durante l'inferenza, senza toccare i pesi (lezione 5.3).
- **Steering vector**: la direzione stessa, ottenuta di solito come differenza di medie tra due insiemi di attivazioni che differiscono per la proprieta' voluta.
