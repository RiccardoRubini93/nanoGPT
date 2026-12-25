# LLM lab: esperimenti con un piccolo GPT

Un piccolo GPT addestrato da zero su TinyStories (storie per bambini in inglese), poi
"fine-tunato" per rispondere come Yoda, con gli strumenti per guardare dentro le sue previsioni:
quale token arriva dopo, con che probabilità, quanto è sorprendente una frase.

Basato su [nanoGPT](https://github.com/RiccardoRubini93/nanoGPT) (commit `93a43d9`), branch `llm-lab`.
`model.py` e `train.py` non sono stati riscritti: il codice nuovo è in `experiments/`, `cloud/`,
`config/` e `data/tinystories`, `data/yoda`.

## Installazione (Mac con Apple Silicon)

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import torch; print(torch.backends.mps.is_available())"   # deve stampare True
.venv/bin/python -m pytest tests -q                                             # test, senza download
```

`train.py`, `sample.py` e `bench.py` scelgono da soli il device: `cuda` se c'è, altrimenti `mps` (GPU del Mac)
o `cpu`, con `float32` e senza `torch.compile` fuori da CUDA. Le opzioni `--device=...` ecc. hanno sempre la precedenza.

## I modelli

| Cartella | Cosa è | Come si ottiene |
|---|---|---|
| `out-tinystories-mac` | versione breve (600 iterazioni, ~10 min sul Mac), per sviluppo e prove | `train.py config/train_tinystories_mac.py --out_dir=out-tinystories-mac --max_iters=600 --lr_decay_iters=600 --warmup_iters=100` |
| `out-tinystories-gcp` | modello completo (24.000 iterazioni) addestrato su una GPU L4 di Google Cloud | `cloud/ISTRUZIONI.md` |
| `out-yoda` | il modello completo dopo il fine-tuning "parla come Yoda" | `cloud/ISTRUZIONI.md`, sezione 6 |
| `out-random` | stessa architettura, pesi casuali, mai addestrato: il punto di partenza di ogni training | `experiments/random_init.py --like=out-tinystories-mac --out_dir=out-random` |
| `out-shakespeare` | i pesi di `out-random` addestrati 800 iterazioni su Shakespeare (token GPT-2, ~13 min sul Mac) | `data/shakespeare/prepare.py`, poi i passi in `config/train_shakespeare_from_random.py` |

Architettura: 8 layer, 8 head, 256 dimensioni, contesto di 256 token, tokenizer GPT-2 (~19M parametri,
di cui ~13M sono la tabella degli embedding del vocabolario da 50.257 token).

Dati: `data/tinystories/prepare.py` (~474M token di training) e `data/yoda/prepare.py` (~1.600 esempi).

## Strumento 1: `experiments/probe.py` (riga di comando)

Carica il modello in `--out_dir` (default `out-tinystories-gcp`) e risponde a domande sulle probabilità.
I token sono sempre mostrati tra apici, così lo spazio iniziale si vede: `' time'` e `'time'` sono token diversi.
Nei prompt, `\n` diventa un a capo. Tutti i comandi accettano `--csv=file.csv` e `--plot=file.png`
e `--device=cpu|mps|cuda`.

```bash
# i token più probabili dopo un prompt
.venv/bin/python experiments/probe.py next "Once upon a" --out_dir=out-tinystories-mac --top_k=10

# probabilità di più continuazioni (totale, per token, media per token)
.venv/bin/python experiments/probe.py score "The cat sat on the" " mat" " floor" " moon" --out_dir=out-tinystories-mac

# quanto è sorprendente ogni token di una frase (bit), e il suo rank
.venv/bin/python experiments/probe.py surprisal "Lily went to the park with her dog." --out_dir=out-tinystories-mac

# come cambia il prossimo token tra due prompt
.venv/bin/python experiments/probe.py compare "The boy was" "The girl was" --out_dir=out-tinystories-mac

# la stessa distribuzione a diverse temperature, con l'entropia
.venv/bin/python experiments/probe.py temperature "Once upon a" --temperatures 0.5 1 2 --out_dir=out-tinystories-mac
```

Cose da sapere per leggere i risultati:

- una parola può essere fatta di più token: la sua probabilità è il prodotto delle probabilità condizionali
  (si sommano le log-probabilità);
- la probabilità di `' cat'` include anche `' cats'`, `' catch'`...: `score` mostra quanta probabilità va a
  token che allungano la parola ("la parola continua");
- continuazioni di lunghezza diversa non sono confrontabili direttamente: guarda anche la media per token;
- prompt + continuazione non possono superare 256 token (il contesto del modello): in quel caso c'è un errore chiaro.

## Strumento 2: `experiments/attention.py` (pesi di attention)

Per una frase, quali token precedenti guarda ciascuna testa di un layer. I pesi vengono ricalcolati
con un hook sull'input dei moduli di attention, senza cambiare il forward di `model.py`.

```bash
# una testa, con i pesi scritti nelle celle (frasi brevi)
.venv/bin/python experiments/attention.py "Lily went to the park with her dog. She" --out_dir=out-tinystories-mac --layer=0 --head=0
# tutte le 8 teste di un layer
.venv/bin/python experiments/attention.py "Lily went to the park with her dog. She" --out_dir=out-tinystories-mac --layer=7 --head=all
```

Stampa, per ogni token, il token che guarda di più, e salva la heatmap in `experiments/outputs/`
(righe = token che guarda, colonne = token guardato; il triangolo in alto è vuoto perché un token non vede il futuro).

## Strumento 3: interfaccia web locale

```bash
.venv/bin/python experiments/webui/server.py      # trova da solo tutte le cartelle out-*/ con un ckpt.pt
# poi apri http://localhost:8000
```

- **Genera**: il testo compare token per token, colorato in base alla probabilità che il modello gli dava;
  passando il mouse su un token vedi le 5 alternative più probabili in quel punto.
- **Prossimo token**: il prompt diviso in token e i 10 token più probabili come seguito.
- **Confronta con**: stesso prompt su due modelli affiancati (per esempio `out-yoda` e `out-tinystories-gcp`).
- Temperatura (0 = sempre il token più probabile), top_k, seed (stesso seed = stesso testo),
  "ferma a `<|endoftext|>`".

Solo libreria standard Python (nessuna dipendenza in più), in ascolto solo su `localhost`.

## Training su Google Cloud

Il run completo richiede ~6 ore sul Mac (870 ms/iterazione misurati su MacBook Air M4)
e ~15–30 minuti su una GPU NVIDIA L4 (stima). Gli script e la guida passo passo sono in
[`cloud/ISTRUZIONI.md`](cloud/ISTRUZIONI.md).

## Tre esperimenti suggeriti

### 1. Cosa impara il modello, e quando
Confronta la versione breve (`out-tinystories-mac`, 600 iterazioni) con quella completa (`out-tinystories-gcp`)
sulla stessa frase:

```bash
for m in out-tinystories-mac out-tinystories-gcp; do
  .venv/bin/python experiments/probe.py surprisal "Tom was sad because he lost his red ball." --out_dir=$m --plot=surprisal-$m.png
done
```

Ci si aspetta che le parole "grammaticali" (`' was'`, `' his'`, `'.'`) diventino prevedibili presto, mentre quelle
che dipendono dal significato (`' sad'` dopo "lost his ball", `' ball'` dopo `' red'`) migliorino solo col training lungo.

### 2. Quanto il contesto sposta le probabilità
Con `compare`, cambia una sola parola del prompt e guarda come si sposta la distribuzione:

```bash
.venv/bin/python experiments/probe.py compare "Lily was very happy because" "Lily was very sad because" --out_dir=out-tinystories-gcp --plot=compare.png
.venv/bin/python experiments/probe.py score "Tom gave the ball to" " his" " her" " the" --out_dir=out-tinystories-gcp
```

Il primo mostra quanto "sad"/"happy" cambia ciò che il modello si aspetta (divergenza KL in bit); il secondo
quanto il modello ha imparato le associazioni tra nomi e pronomi presenti nelle storie (e i loro stereotipi).

### 3. Cosa cambia il fine-tuning Yoda
Lo stesso prompt prima e dopo il fine-tuning:

```bash
.venv/bin/python experiments/probe.py next "English: You must learn the ways of the Force.\nYoda:" --out_dir=out-tinystories-gcp
.venv/bin/python experiments/probe.py next "English: You must learn the ways of the Force.\nYoda:" --out_dir=out-yoda
.venv/bin/python experiments/probe.py score "Learn the ways of the Force," " you" " we" " I" --out_dir=out-yoda
```

Dopo il fine-tuning il primo token più probabile dovrebbe essere quello che inizia la frase "rovesciata"
(`' Learn'` invece di `' You'`). Nell'interfaccia web, con "Confronta con", si vede la stessa differenza sul testo generato.
Prova anche domande fuori dalle storie per bambini ("Question: What is the capital of France?\nYoda:"):
lo stile di Yoda rimane, il contenuto è inventato.
