# Contribuire a LLM Lab

Grazie! Questo laboratorio migliora con issue e PR. Poche regole, ma ferme.

## Le tre regole d'oro

1. **Ogni lezione deve girare da sola. Moduli 1-5: solo NumPy.**
   `python3 moduloX/lezioneYY_nome.py` deve funzionare senza altri install.
   La trasparenza totale e' l'identita' del progetto. Unica eccezione,
   dichiarata: il modulo 6 (il ponte) richiede torch e nient'altro.
   Nuove dipendenze non si accettano in nessun modulo.

2. **Ogni affermazione deve avere il suo esperimento.**
   Se una lezione dice "X migliora Y", il codice deve misurarlo e l'output
   deve mostrarlo. Niente affermazioni sulla fiducia.

3. **I fallimenti istruttivi si documentano, non si nascondono.**
   Se durante lo sviluppo trovi un bug interessante o un risultato che
   contraddice l'attesa, quello E' materiale didattico: raccontalo
   nell'intestazione o nella "lettura" dell'output.

## Formato di una lezione

- Intestazione: docstring con il CONCETTO spiegato in modo autosufficiente
  (deve reggere riletta a distanza di settimane, senza il codice).
- Codice commentato sul PERCHE', non sul cosa.
- Output con sezione "lettura" che interpreta i numeri.
- In coda: 3 esercizi (base / medio / sfida) come blocco commento.
- Se aggiungi esercizi, aggiungi la traccia in SOLUZIONI.md.

## Come proporre

- **Bug o errore concettuale**: apri una issue con il comando eseguito e
  l'output. Gli errori concettuali sono i benvenuti piu' preziosi.
- **Miglioramento a una lezione**: PR piccola e mirata, una lezione per PR.
- **Lezione nuova**: apri prima una issue di proposta (titolo, concetto,
  quale esperimento la dimostra, in quale modulo va).

## Prima di aprire una PR

Esegui la regressione locale:

```bash
for f in modulo*/lezione*.py; do timeout 300 python3 "$f" > /dev/null 2>&1 \
  && echo "OK  $f" || echo "ERR $f"; done
```

Tutte le lezioni devono essere OK. La CI fara' lo stesso controllo.

## Lingua

Il corso e' in italiano ed e' una scelta identitaria (il materiale LLM di
qualita' in italiano scarseggia). PR di traduzione inglese sono benvenute
in una cartella `en/` separata, se mantengono la parita' col contenuto.
