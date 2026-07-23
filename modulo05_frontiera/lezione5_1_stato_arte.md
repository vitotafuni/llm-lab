# Stato dell'arte: editing + quantizzazione a basso bit

_Ricerca svolta durante la notte. Sintesi onesta di cosa esiste e dove c'e'
ancora spazio, basata su lavori reali trovati (riferimenti in fondo)._

## 1. Cosa abbiamo costruito noi, e come si chiama "nel mondo vero"

Ogni mattone del nostro progetto ha gia' un nome e una letteratura:

| Nostro file | Nome reale | Stato |
|---|---|---|
| lezione 2.1 editing rango-1 | ROME (Meng 2022) | consolidato |
| lezione 2.5 MEMIT con protezione | MEMIT (Meng 2022), AlphaEdit (null-space) | consolidato |
| lezione 4.2 compensazione errore | GPTQ (Frantar 2022) | consolidato |
| lezione 4.2 per-canale, lezione 4.4 livelli | quantizzazione non-uniforme, NF4 (QLoRA) | consolidato |
| lezione 4.4 vettoriale a coppie | QuIP#, AQLM, GLVQ (2024-2025) | **frontiera attuale** |
| lezione 4.3 QAT | QAT + STE | consolidato |
| lezione 2.2 LoRA | LoRA, QLoRA (Dettmers 2023) | consolidato |

Conclusione dura ma utile: **nessuna delle idee "grandi" e' nuova.** La
spezzata intelligente (livelli dove stanno i pesi) e' del 2022-23; la spezzata
multidimensionale (vettoriale) e' la frontiera 2024-25 (QuIP#, AQLM, GLVQ).

## 2. Il "muro" che avevamo individuato e' un risultato noto

IR-QLoRA lo formalizza con l'informazione mutua: un peso a 4 bit ha 4096x meno
candidati di rappresentazione del fp16; l'entropia massima crolla. E' esatta-
mente il nostro conteggio "4 valori non possono codificarne 65000". Non e'
aggirabile: e' teoria dell'informazione, non ingegneria.

## 3. Dove c'e' ancora una crepa (e l'abbiamo quasi toccata)

L'incrocio **editing localizzato dei pesi (ROME/MEMIT) su un modello GIA'
quantizzato a basso bit** e' poco esplorato, e per una ragione precisa:

- QLoRA / ApiQ / QWHA fanno *fine-tuning* di modelli quantizzati, ma con
  ADAPTER SEPARATI (BA) a lato del peso congelato. Non e' editing localizzato:
  non toccano il peso quantizzato, gli affiancano roba.
- MobiEdit (2025) fa editing su modelli quantizzati su mobile, MA **bara in
  modo istruttivo**: tiene il layer da editare (e quello precedente) in
  FLOATING POINT, e quantizza solo il resto. Cioe' evita il problema di
  editare DENTRO la griglia: i pesi che tocca non sono quantizzati.

Quindi la domanda aperta e': **si puo' applicare un edit rango-1 / MEMIT
direttamente ai pesi quantizzati, in modo che il risultato RESTI sulla griglia
di quantizzazione (resti a 2/4 bit) senza dover tornare a fp16 e senza far
crollare il modello?**

Il lavoro piu' recente (doc "QAT bias to low-loss basin", 3 settimane fa) da'
la cornice teorica: PTQ fallisce quando l'edit/arrotondamento ti spinge FUORI
dal "bacino di bassa perdita". Un edit ingenuo seguito da ri-quantizzazione
rischia proprio questo. La domanda diventa: **come fare un edit che atterri su
un punto della griglia ANCORA dentro il bacino?**

## 4. La nostra ipotesi sperimentale (file lezione 5.2)

"Quantization-aware editing": invece di
   (a) edit in fp16  ->  poi ri-quantizza   [rischia di uscire dal bacino]
fare
   (b) cercare il ΔW che impone il fatto nuovo MA tale che W+ΔW, una volta
       proiettato sulla griglia di quantizzazione, dia ancora il fatto nuovo
       E preservi i vecchi.

E' MEMIT (preservazione+memorizzazione) con un VINCOLO IN PIU': il risultato
deve vivere sulla griglia. Concettualmente: unire il vincolo di preservazione
di MEMIT/AlphaEdit con la proiezione-su-griglia di QAT/STE, in forma di
editing (pochi fatti, niente training completo).

Lo testiamo in piccolo nel file lezione 5.2. NON e' una pubblicazione: e' un
prototipo che misura se l'idea ha gambe, sul nostro modellino. Se le ha,
diventa la base per provarla su un modello vero.

## 5. Verdetto onesto sulla "possibilita' di un paper"

- Un paper su "piazzare i livelli meglio": **no**, gia' fatto.
- Un paper su "editing su modello quantizzato che resta sulla griglia,
  preservando i fatti vecchi, senza tornare a fp16": **forse**, ma va
  verificato che non esista gia' (MobiEdit e' vicino ma diverso) e dimostrato
  su modelli veri contro baseline (edit-then-requantize, MobiEdit-style FP).
- Il contributo plausibile non e' una tecnica nuova da zero, ma una
  COMBINAZIONE mirata (MEMIT-preservation + grid-projection STE) per un caso
  d'uso reale: aggiornare fatti in un LLM gia' deployato a 4/2 bit su device,
  senza riportarlo a fp16.

## Riferimenti (trovati durante la ricerca)
- ROME / MEMIT: Meng et al. 2022 (locate-and-edit, MLP come memoria associativa)
- AlphaEdit: null-space projection per preservare la conoscenza durante l'edit
- EMMET / "Unified Framework": ROME e MEMIT come preservation-memorization
- GPTQ: Frantar et al. 2022 (compensazione errore via Hessiana)
- QLoRA / NF4: Dettmers et al. 2023 (fine-tuning di modelli quantizzati 4-bit)
- ApiQ, QWHA: PEFT quantization-aware (init degli adapter per ridurre l'errore)
- QuIP#, AQLM, GLVQ: quantizzazione vettoriale, frontiera 2-bit 2024-2025
- IR-QLoRA: argomento informazione-mutua del degrado (il "muro")
- OneBit: QAT spinto a 1-bit (batte i 2-bit PTQ)
- MobiEdit 2025: editing on-device su modello quantizzato (layer editato in FP)
- "QAT gradients bias to low-loss basin" 2025: cornice geometrica PTQ vs QAT
