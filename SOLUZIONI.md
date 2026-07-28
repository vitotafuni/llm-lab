# Tracce di soluzione

Non soluzioni complete (l'obiettivo resta sperimentare), ma la direzione
giusta e il risultato che dovresti osservare. Numerazione: esercizio 1/2/3
di ogni lezione.

## Modulo 1

**Lezione 1.1.** (1) La parola nuova finisce vicina ai token con cui condivide
i contesti; con 3 sole frasi la vicinanza e' rumorosa. (2) D=4 alza la loss
(capacita' insufficiente); D=16 non la abbassa quasi (su questo corpus la
loss e' limitata dall'ambiguita', non dalla capacita'). (3) Serve che il
corpus contenga coppie minime sistematiche (re/re', gatto/gatti in contesti
paralleli): la dimensione emerge solo se e' UTILE per predire.

**Lezione 1.2.** (1) Si', con C=1 la media di un solo embedding e' l'embedding:
ritrovi ~la loss del bigram. (2) Frase tipo "il re che la regina ama governa":
serve C che copra la distanza soggetto-verbo. (3) Pesi decrescenti verso il
passato aiutano poco qui; il punto e' che pesi FISSI non possono adattarsi al
contenuto -- il motivo d'essere dell'attention.

**Lezione 1.3.** (1) Il peso si concentra sulle parole informative (soggetti,
verbi), quasi mai sugli articoli. (2) Con Wq=0 tutti i punteggi diventano
uguali -> softmax uniforme -> esattamente la media della lezione 1.2. (3) Due
teste da D/2: loss simile o leggermente migliore; il guadagno vero arriva su
task dove servono relazioni DIVERSE in parallelo.

**Lezione 1.4.** (1) Senza /sqrt(Dh) il check fallisce su Wq/Wk: l'analitico
non combacia col numerico. E' il workflow: rompi -> il check te lo dice.
(2) Si': senza POS le due frasi producono la stessa rappresentazione
(l'attention e' invariante all'ordine) e le predizioni collassano.
(3) L=3 migliora poco e costa ~50% in piu': su un task cosi' piccolo la
profondita' extra non ha nulla da imparare.

**Lezione 1.5.** (1) Con 100 fusioni quasi tutte le parole del corpus diventano
token unici; token/parola scende verso 1. (2) Si': emergono pezzi tipo
'guarda'+'boschi' se le sotto-parti ricorrono. (3) Il vocabolario scende, le
sequenze si allungano (~2x), servono piu' passi; la loss per-token non e'
direttamente confrontabile (unita' diverse!).

**Lezione 1.6.** (1) T=5: quasi uniforme, testo incoerente; T=0.001: sempre la
stessa frase (greedy). (2) La curva distinte-vs-T cresce ripida tra 0.3 e 1.5
poi satura. (3) Il greedy puo' ciclare ("il re ama la regina il re ama...");
penalizzare i token gia' emessi spezza il ciclo.

## Modulo 2

**Lezione 2.1.** (1) Si': il collaterale colpisce i fatti con chiave simile al
NUOVO contesto editato, quindi fatti diversi. (2) Il coseno pre-edit predice
bene: sopra ~0.5 il fatto e' a rischio. (3) Con forza ~2-3 il collaterale
sparisce ma spesso il fatto nuovo non vince piu': il trade-off e' reale e
motiva MEMIT (lezione 2.5).

**Lezione 2.2.** (1) r=1: ~40 parametri, fatica coi fatti multipli; r=8: impara
tutto ma i parametri quadruplicano. (2) Senza rehearsal i vecchi crollano;
bastano tipicamente pochi esempi vecchi (prova ~25-50%) per salvarli.
(3) Sommare due adapter interferisce se i fatti condividono direzioni: e' il
motivo per cui in pratica si fondono con cura o si attivano uno alla volta.

**Lezione 2.3.** (1) Sotto ~0.7 la memoria 'ruba' contesti estranei; il massimo
totale sta di solito tra 0.8 e 0.9. (2) Con chiavi simili (contesti quasi
uguali) si recupera il fatto sbagliato: il limite e' la qualita' delle
rappresentazioni. (3) Rimuovere = cancellare la riga, e il comportamento
torna ESATTAMENTE base: confronta con la lezione 2.1 dove "rimuovere" un edit
dai pesi richiede un anti-edit.

**Lezione 2.4.** (1) Si': con ~100-300 passi impari il nuovo perdendo poco;
e' il "low learning rate / early stopping" come mitigazione. (2) Meta' basta
quasi sempre; un quarto inizia a perdere. (3) Congelare tutto tranne W e' una
via di mezzo: meno forgetting dell'ingenuo, meno capacita' di LoRA+rehearsal.

**Lezione 2.5.** (1) Togliendo la chiave di "diventera" il collaterale torna
proprio li': la protezione e' selettiva, protegge cio' che dichiari.
(2) Lambda alto = piu' conservatore (edit piu' debole); basso = piu'
aggressivo. (3) Il secondo edit puo' rompere il primo; aggiungendo la chiave
del primo a K0 del secondo, sopravvivono entrambi: e' l'editing SEQUENZIALE,
il caso reale.

**Lezione 2.6.** (1) I trend reggono: ingenuo peggiora ancora, rehearsal tiene.
(2) Con ~5-6 coppie di parafrasi la forma girata inizia a funzionare: la
struttura emerge dalla ripetizione sistematica. (3) Esempio di Prova D: due
fatti in conflitto insegnati in sequenza; misura quale "vince" e se il
metodo se ne accorge.

**Lezione 2.7.** (1) Si': inizializzato dai vicini sbagliati eredita il
comportamento sbagliato (zero-shot verso 'campo' invece che verso i regali).
(2) E cresce di una riga e W di una colonna per token; verifica shape (V,D) e
(D,V) coerenti col vocabolario. (3) Da sottopezzi conviene quando non hai
sinonimi noti ma la parola e' morfologicamente trasparente.

**Lezione 2.8.** (1) Si': togliendo le parole-funzione (il, la, e, di, ...) la
media resta con i soli token di contenuto, che portano il tema; il retrieval
sale perche' le stopword, comuni a TUTTI i gruppi, spingono i vettori verso una
direzione condivisa (e' l'anisotropia della parte B in miniatura). (2) tau
piccola (0.01) rende la loss molto ripida: separa nettamente ma e' instabile
(gradiente numerico rumoroso); tau grande (1.0) ammorbidisce e separa meno. Il
coseno intra-gruppo cresce e l'inter-gruppo cala man mano che l'InfoNCE lavora.
(3) No: la media dei token di "il re ama la regina" e "il re NON ama la regina"
e' quasi identica (una parola su sei), il coseno resta altissimo e l'embedding
NON distingue la negazione. E' il limite noto della ricerca semantica e il
motivo per cui il RAG a volte recupera il documento col significato opposto.

## Modulo 3

**Lezione 3.1.** (1) Domande mai viste: il modello va quasi a caso -- con 6
dialoghi memorizza, non generalizza (limite dichiarato). (2) Senza rehearsal
le risposte funzionano ma "il re..." degrada: il forgetting colpisce la
lingua. (3) Aggiungi <fine> in coda alle risposte nel dataset; il modello
impara a emetterlo e tu fermi la generazione quando esce: e' lo stop token.

**Lezione 3.2.** (1) Beta 0.1: spostamento lento e gentile; beta 10: rapido ma
il margine satura subito e rischi il collaterale. (2) Simmetrico si', ma
parte gia' "in vantaggio" (il prior era regale): servono meno passi.
(3) Senza riferimento la spinta non si ferma mai: i logits degli altri token
degradano e il modello si deforma -- hai osservato il reward hacking.

**Lezione 3.3.** (1) Successo cresce ripido fino a N~10-20 poi satura; il costo
cresce lineare: il ginocchio e' il punto operativo. (2) Si': senza validatore
B ricade quasi al livello di A -- l'harness vale quanto il suo verificatore.
(3) L'harness D (rigenera vietando l'errore) di solito sta tra A e C: meglio
del one-shot, sotto il planner, con costo intermedio.

## Modulo 4

**Lezione 4.1.** (1) 1T fp16 = ~1.9 TB (no); int4 = ~465 GiB su 640 GB di
8xGPU: si', stretto. (2) 70B, 100k token: ~decine di GB di sola cache (vedi
lezione 4.6 per il conto esatto). (3) taglia_max = GB*1.07/byte_per_peso.

**Lezione 4.2.** (1) Con 4 esempi la compensata degrada ma resta sopra la
per-canale: l'Hessiana stimata e' rumorosa. (2) Il ginocchio e' tra 3 e 4
bit: sotto i 4 l'errore esplode. (3) Proteggendo la colonna peggiore a fp32
recuperi molto pagando ~1/V della memoria: e' la precisione mista.

**Lezione 4.3.** (1) A 4 bit il vantaggio QAT si riduce molto: PTQ perde gia'
poco, c'e' meno da recuperare. (2) QAT a 2 bit valutato a 4 regge bene (la
griglia fine contiene quella grossa); il contrario no. (3) Spesso basta:
gli embedding tollerano la precisione piena e W e' il collo di bottiglia.

**Lezione 4.4.** (1) I centroidi si addensano dove sta la massa dei pesi
(vicino a zero), con uno per gli outlier. (2) Le terzine guadagnano ancora
ma il dizionario cresce (64 prototipi) e la ricerca costa. (3) La griglia da
quantili gaussiani (stile NF4) arriva vicino al k-means senza addestamento:
e' il motivo per cui NF4 e' lo standard di QLoRA.

**Lezione 4.5.** (1) M-series (~400 GB/s) sta tra desktop e GPU: ecco il
successo dei Mac per LLM locali. (2) Nel prompt lungo (compute-bound) il
rapporto GPU/CPU esplode a ~1000x: e' l'altro regime. (3) Con meta' pesi su
SSD la banda effettiva crolla verso i 5 GB/s del disco: un 70B scende sotto
1 token/s -- possibile, non usabile.

**Lezione 4.6.** (1) 70B a 1M token: ~2.6 TB di cache -- il contesto E' il
problema. (2) Il tempo segue le operazioni a grandi n (a piccoli n dominano
gli overhead Python). (3) Sliding window: costo e memoria costanti, ma il
modello non "vede" piu' l'inizio: e' il trade-off dei contesti lunghi reali.

**Lezione 4.7.** (1) Si': a T=10 la distribuzione del maestro e' quasi uniforme,
i soft target 'annegano' il segnale e lo studente peggiora (la loss risale). Il
punto migliore e' moderato (qui T~1-2): abbastanza da scoprire la coda, non
tanto da appiattirla. (2) A 4 bit la conoscenza sopravvive quasi tutta: la PTQ
a 4 bit perde poco (lezione 4.2) e i soft target restano informativi; a 2 bit il
maestro degrada e la distillazione eredita il danno. (3) Su questo giocattolo
il gap D=32->D=8 e' piccolo, quindi il 'teacher assistant' (32->16->8) aggiunge
poco o nulla rispetto al diretto: il passaggio intermedio aiuta quando il gap
maestro-studente e' GRANDE (il regime reale). Riportare il numero come viene.

**Lezione 4.8.** (1) Aumentando gli esperti su un corpus cosi' piccolo il
router non trova abbastanza struttura da separare: il carico si concentra su
pochi e compaiono esperti quasi morti (carico ~0). E' il motivo per cui il
numero di esperti non si scala a piacere: servono dati che giustifichino la
partizione. (2) Il carico si pareggia, ma la loss principale peggiora
leggermente: stai forzando il router a usare esperti che non avrebbe scelto.
E' il trade-off reale — si accetta un po' di loss per non sprecare capacita'
(e, nei sistemi distribuiti, per non saturare una sola GPU). (3) RAM =
T x byte_per_peso (TUTTI i parametri devono essere residenti); FLOP/token ~
proporzionali ai soli attivi, cioe' ~T x (k/N) piu' le parti condivise. Per un
284B con esperti a 2 bit: ~284e9 x 0.25 byte ~ 71 GB per i soli esperti, piu'
router/shared/embedding in precisione alta e la KV-cache: si arriva
all'ordine dei ~100 GB dichiarati. Il conto torna.

## Modulo 5

**Lezione 5.2.** (1) Riproduci: ri-calibrazione totale a 2 bit -> vecchi 0/6.
(2) Converge in ~5-10 iterazioni; oltre non peggiora (il punto fisso e'
stabile). (3) Il piano minimo: Llama-3-8B quantizzato GPTQ 4-bit; dataset
CounterFact; baseline edit-then-requantize e layer-in-fp (MobiEdit-style);
metriche efficacy/paraphrase/neighborhood + perplexity su WikiText; ablation
su ri-calibrazione totale vs selettiva.

**Lezione 5.3.** (1) Dipende: alcune proprieta' sono piu' 'lineari' di altre.
Ripeti la parte A (margine intra-inter) sulla nuova coppia: se il margine e'
piccolo la direzione e' rumore e l'effetto sara' debole/incoerente. (2) No,
non si sommano linearmente: v1 e v2 non sono ortogonali, quindi la massa e la
PPL con v1+v2 non sono la somma dei due effetti -- interferiscono, come i delta
dell'editing quando condividono direzioni. (3) Cambia: applicare la direzione
ai valori v dell'attention (a monte) si propaga in modo diverso dalla somma
sulla rappresentazione finale; nei modelli veri il PUNTO di applicazione (quale
strato) e' una leva potente e molto studiata.

## Modulo 6

**Lezione 6.1.** (1) Adam converge in ~1/4 dei passi di SGD: confronta con
l'Adam a mano della lezione 1.4 (stessa formula, momento+varianza). (2) A
D=16 domina l'overhead di lancio dei kernel: la GPU vince solo quando c'e'
abbastanza lavoro parallelo per saturarla (lezione 4.5). (3) Con stessi pesi
iniziali e stesso batch, i gradienti di W combaciano a ~1e-6: l'autograd
calcola ESATTAMENTE le tue derivate a mano.

**Lezione 6.2.** (1) Si': con 2000 passi il modello memorizza il corpus
giocattolo e lo rigenera quasi identico -- overfitting da corpus microscopico.
(2) Su un corpus vero: prima emergono le parole (~1-2k passi), poi la
punteggiatura sensata, poi frasi brevi; annotare i passi rende visibile
la "nascita" della lingua. (3) Col BPE le sequenze si accorciano ~3-4x e la
loss per carattere migliora a parita' di calcolo: e' il motivo per cui
tutti i modelli veri usano sottoparole (lezione 1.5).

