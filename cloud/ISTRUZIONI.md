# Istruzioni: training di TinyStories su Google Cloud, inferenza e fine-tuning Yoda in locale

Guida passo passo per:

1. creare una VM con GPU NVIDIA L4 su Google Cloud;
2. preparare il dataset TinyStories sulla VM;
3. lanciare il training (prima una prova, poi il run completo);
4. scaricare i pesi sul Mac e cancellare la VM;
5. testare l'inferenza in locale sul Mac;
6. fare il fine-tuning "parla come Yoda" sul Mac.

Tutti i comandi si lanciano **dal Mac, dalla cartella del repo** (`~/LLM-lab`), salvo dove indicato.
Le impostazioni comuni (progetto, zona, tipo di macchina) sono in `cloud/config.sh`.

---

## 0. Prerequisiti (una volta sola)

| Cosa | Come verificarlo |
|---|---|
| `gcloud` installato e autenticato con l'account giusto | `gcloud auth list`: l'account attivo deve avere accesso a `d-one-deploy-mark1` |
| Accesso al progetto | `gcloud projects describe d-one-deploy-mark1` |
| Quota GPU globale ≥ 1 | vedi sotto (deve stampare `1`) |
| Ambiente locale pronto (`.venv`) | `.venv/bin/python -c "import torch; print(torch.backends.mps.is_available())"` |

```bash
gcloud compute project-info describe --project=d-one-deploy-mark1 --flatten=quotas \
  --format="csv[no-heading](quotas.metric,quotas.limit)" | grep GPUS_ALL_REGIONS
```

Gli script non usano né modificano il progetto predefinito di `gcloud`: passano sempre
`--project` e `--zone` in modo esplicito.

**Costi:** la VM `g2-standard-4` (1× L4, 4 vCPU, 16 GB) costa **~0,68 €/h** finché esiste.
L'intero percorso dura circa un'ora, quindi meno di 1 €. **Dimenticarla accesa costa ~16 € al giorno**:
il passo 5 (cancellazione) non è facoltativo.

---

## 1. Creare la VM

```bash
cloud/create_vm.sh
```

Lo script:

- controlla che la quota GPU sia almeno 1 e che la VM `nanogpt-l4` non esista già;
- chiede conferma (scrivi `si`);
- crea la VM in `europe-west4-a` con l'immagine *Deep Learning VM* (`common-cu129-ubuntu-2404-nvidia-580`)
  e un disco da 100 GB.

**Al primo avvio la VM installa il driver NVIDIA: servono alcuni minuti.** Il passo successivo lo aspetta da solo.

> Se la zona non ha L4 disponibili in quel momento (errore `ZONE_RESOURCE_POOL_EXHAUSTED`),
> cambia `ZONE` in `cloud/config.sh` con `europe-west4-b` o `europe-west4-c` e rilancia.

La prima connessione SSH crea la chiave `~/.ssh/google_compute_engine` se non esiste già.

---

## 2. Preparare ambiente e dataset sulla VM

```bash
cloud/setup_vm.sh
```

Lo script:

1. crea un archivio del codice (solo i file noti a git: niente `.venv`, dati o checkpoint, ~0,5 MB)
   e lo copia sulla VM in `~/LLM-lab`. **Non serve nessun `git push`**;
2. sulla VM lancia `cloud/remote/setup.sh`, che:
   - aspetta che il driver NVIDIA sia pronto (`nvidia-smi`);
   - installa `uv` e crea `.venv` con Python 3.12 e le versioni di `requirements.txt`
     (su Linux `torch` viene installato nella versione CUDA, ~3 GB);
   - verifica che PyTorch veda la GPU;
   - scarica e tokenizza TinyStories con `data/tinystories/prepare.py` (~1 GB di download, ~10–15 min).

**Cosa devi vedere nell'output:**

```
NVIDIA L4, 580.xx, 23034 MiB
torch 2.16.0 cuda 12.x
gpu NVIDIA L4 bf16 True
train has ~470,000,000 tokens      (valore indicativo)
val has ~4,700,000 tokens          (valore indicativo)
```

Se rilanci lo script (per esempio dopo aver modificato il codice), il codice viene ricopiato
ma `.venv` e i file `.bin` già pronti non vengono rifatti.

---

## 3. Lanciare il training

### 3a. Prova breve (obbligatoria prima del run completo)

```bash
cloud/train_vm.sh test
```

Esegue 200 iterazioni in `out-test/`, poi **riprende dal checkpoint** fino a 300.
Dura pochi minuti. Controlla che:

- il log mostri `device=cuda dtype=bfloat16 compile=True`;
- la loss iniziale sia **~10,8** (≈ ln 50257: il modello non sa ancora niente) e poi scenda;
- la prima iterazione sia lenta (`torch.compile` compila il modello, ~1 min), le successive veloci;
- dopo `== ripresa da checkpoint` compaiano `Resuming training from out-test` e le iterazioni ripartano da 200.

Annota i **ms per iterazione** a regime: 24.000 × ms/iter dà la durata del run completo
(stima teorica: 40–70 ms/iter, cioè 15–30 minuti; sul Mac M4 erano 870 ms/iter, ~6 ore).

### 3b. Training completo

```bash
cloud/train_vm.sh full
```

Avvia `train.py config/train_tinystories_gpu.py` **in background** sulla VM: il training continua
anche se chiudi il terminale o cade la connessione. Il log è in `~/LLM-lab/out-tinystories/train.log` sulla VM.

La config è quella del Mac (8 layer, 8 head, 256 dimensioni, contesto 256, batch 32, 24.000 iterazioni),
con `device='cuda'`, `dtype='bfloat16'` e `compile=True`. Un checkpoint viene salvato ogni 1.000 iterazioni
in `out-tinystories/ckpt.pt`.

### 3c. Seguire l'avanzamento

```bash
cloud/train_vm.sh status
```

Mostra le ultime righe del log, l'uso della GPU e se il training è `IN CORSO` o `TERMINATO`.
Per seguirlo in diretta:

```bash
gcloud compute ssh nanogpt-l4 --project=d-one-deploy-mark1 --zone=europe-west4-a \
  --command="tail -f LLM-lab/out-tinystories/train.log"
```

(`Ctrl+C` interrompe solo la visualizzazione, non il training.)

**Come leggere il log:**

- `step N: train loss X, val loss Y` (ogni 1.000 iterazioni): la loss di validazione deve scendere.
  A fine training ci si aspetta indicativamente **1,5–2** (valore non ancora verificato);
- `iter N: loss X, time Y ms`: loss del singolo batch e tempo per iterazione;
- `mfu` è calcolato rispetto a una A100: per la L4 va moltiplicato per ~2,6. Si può ignorare.

Il training è finito quando `status` mostra `TERMINATO` e il log arriva a `iter 24000`.

---

## 4. Salvare i pesi sul Mac e cancellare la VM

### 4a. Scaricare checkpoint e log

```bash
cloud/fetch_results.sh
```

Copia sul Mac, in `out-tinystories-gcp/`:

| File | Contenuto | Dimensione |
|---|---|---|
| `ckpt.pt` | pesi del modello (fp32), stato dell'ottimizzatore, configurazione, iterazione, miglior val loss | ~230 MB |
| `train.log` | log completo del training | pochi MB |

Lo stato dell'ottimizzatore serve per riprendere il training o per il fine-tuning (Yoda).
La cartella è esclusa da git (`out*/` in `.gitignore`): **per una copia di sicurezza** duplicala
fuori dal repo, per esempio:

```bash
cp -r out-tinystories-gcp ~/Documents/nanogpt-tinystories-$(date +%Y%m%d)
```

Prima di cancellare la VM verifica che il file sia arrivato integro (passo 5a qui sotto).

### 4b. Cancellare la VM

```bash
cloud/delete_vm.sh
```

Chiede conferma, cancella VM **e disco**, poi elenca VM e dischi rimasti nel progetto:
le due tabelle finali devono essere vuote (o non contenere `nanogpt-l4`). Da qui in poi non si paga più nulla.

---

## 5. Testare l'inferenza in locale (sul Mac)

### 5a. Generare testo con `sample.py`

```bash
.venv/bin/python sample.py --out_dir=out-tinystories-gcp \
  --start="Once upon a time" --num_samples=3 --max_new_tokens=200
```

- Il device viene scelto da solo (`mps` sul Mac); per forzare la CPU: `--device=cpu`.
- Le chiavi con prefisso `_orig_mod.` (dovute a `torch.compile` sulla VM) vengono rimosse da `sample.py`.
- Non esiste `meta.pkl` per TinyStories, quindi compare
  `No meta.pkl found, assuming GPT-2 encodings...`: è corretto, il tokenizer è quello di GPT-2.

Ci si aspetta una breve storia per bambini in inglese, grammaticalmente sensata.
Prova a variare i parametri:

| Opzione | Effetto |
|---|---|
| `--start="Lily wanted to"` | cambia l'inizio della storia |
| `--temperature=0.5` | testo più prevedibile e ripetitivo |
| `--temperature=1.2` | testo più vario e più strano |
| `--top_k=10` | campiona solo tra i 10 token più probabili |
| `--seed=42` | cambia la sequenza casuale (stesso seed = stesso testo) |

### 5b. Usare il modello da Python

Salva il codice in un file **nella cartella del repo** (per esempio `prova_inferenza.py`, così Python trova
`model.py`) e lancialo con `.venv/bin/python prova_inferenza.py`.

```python
import torch, tiktoken
from model import GPT, GPTConfig

ckpt = torch.load('out-tinystories-gcp/ckpt.pt', map_location='cpu')
model = GPT(GPTConfig(**ckpt['model_args']))
state = {k.removeprefix('_orig_mod.'): v for k, v in ckpt['model'].items()}
model.load_state_dict(state)
model.eval()

enc = tiktoken.get_encoding('gpt2')
x = torch.tensor([enc.encode('Once upon a time')])
with torch.no_grad():
    logits, _ = model(x)                    # senza targets: solo l'ultima posizione
# il modello ha 50304 uscite (50257 arrotondato per efficienza): le ultime 47 non sono token veri
probs = torch.softmax(logits[0, -1, :enc.n_vocab], dim=-1)
top = torch.topk(probs, 5)
for p, i in zip(top.values, top.indices):
    print(f'{enc.decode([i.item()])!r:12} {p.item():.3f}')
```

Stampa i 5 token più probabili dopo "Once upon a time" (per esempio `','` con probabilità alta).
Gli strumenti di analisi di `experiments/probe.py` (Fase 2) faranno questo in modo più completo.

---

## 6. Fine-tuning "parla come Yoda" (sul Mac, pochi minuti)

Parte dal modello TinyStories scaricato al passo 4 e gli insegna a rispondere nello stile di Yoda.

### 6a. Preparare i dati Yoda

```bash
.venv/bin/python data/yoda/prepare.py
```

Scarica tre piccoli dataset da Hugging Face (pochi MB) e li unisce:

| Fonte | Esempi | Tipo |
|---|---|---|
| `dvgodoy/yoda_sentences` | 720 | frase → traduzione Yoda |
| `Xamxl/yoda_speak_v1` | 120 | frase → traduzione Yoda |
| `Hassan9/dolly-yoda-qa` | 761 su 1.200 | domanda → risposta Yoda (solo senza testo di contesto e con risposta ≤ 60 token) |

Ogni esempio diventa un testo seguito da `<|endoftext|>`:

```
English: The birch canoe slid on the smooth planks.
Yoda: On the smooth planks, the birch canoe slid. Yes, hrrrm.
```
```
Question: Who was the first Time Magazine Man of the Year?
Yoda: Named Time Magazine's Man of the Year in 1927, Charles Lindbergh was.
```

Risultato: 1.431 esempi di training e 169 di validazione (~55.000 token), divisi per domanda
(la stessa domanda non è mai in entrambi). Le domande di validazione con le risposte di riferimento
sono in `data/yoda/val.jsonl`, per confrontare i modelli.

### 6b. Creare il checkpoint di partenza

```bash
.venv/bin/python experiments/finetune_init.py --src_dir=out-tinystories-gcp --dst_dir=out-yoda
```

Copia **solo i pesi** del modello TinyStories in `out-yoda/ckpt.pt`, con iterazione 0 e ottimizzatore nuovo.
Serve perché `--init_from=resume` da solo continuerebbe il vecchio training: ripartirebbe dall'iterazione
24.000 (learning rate già al minimo, nessun warmup) e con la vecchia miglior val loss, più bassa di quella
iniziale su Yoda, quindi non salverebbe mai.

### 6c. Lanciare il fine-tuning

```bash
.venv/bin/python train.py config/finetune_yoda.py
```

200 iterazioni, ~2–3 minuti sul Mac (misurato: ~420 ms/iter su `mps`). Il log deve mostrare
`Resuming training from out-yoda` e partire da `step 0`. Il dataset è piccolo (un passaggio completo
ogni ~13 iterazioni), quindi il modello va presto in overfitting: la config valuta ogni 20 iterazioni e
**salva solo quando la val loss migliora**. Se la val loss risale mentre quella di training scende,
è overfitting: il checkpoint salvato resta quello migliore.

### 6d. Parlare con Yoda

```bash
.venv/bin/python sample.py --out_dir=out-yoda --num_samples=3 --max_new_tokens=40 \
  --start=$'Question: What is your favourite food?\nYoda:'
```

- `$'...'` serve a mettere un vero "a capo" (`\n`) nel prompt: il formato deve essere uguale a quello del training.
- Il prompt non può contenere il carattere `=` (limite di `configurator.py`); in quel caso scrivilo in un file
  e usa `--start=FILE:prompt.txt`.
- Il modello non si ferma da solo dopo la risposta: dopo `<|endoftext|>` inventa un nuovo esempio. Conta solo la prima risposta.
- Prova anche il formato a traduzione: `--start=$'English: I am going to the park today.\nYoda:'`.

**Cosa aspettarsi:** l'ordine delle parole di Yoda ("To the park today, going I am") e le sue espressioni
("you must", "hrrrm") su frasi semplici. Il modello ha visto solo storie per bambini: su domande di storia,
scienza o matematica il contenuto sarà spesso inventato.

Per vedere la differenza, confronta con il modello prima del fine-tuning:
`--out_dir=out-tinystories-gcp` con lo stesso prompt.

---

## 7. Confronto di architetture (run A, B, C sulla VM)

Tre training da 24.000 iterazioni che differiscono per una sola cosa alla volta, con gli stessi dati,
lo stesso schema di learning rate e gli stessi token visti (8.192 per iterazione, 197 milioni in tutto):

| Run | Config | Architettura | Parametri (nei blocchi) | Cosa misura |
|---|---|---|---|---|
| A | `config/arch_a_baseline.py` | 8 layer × 256, contesto 256 | 19,2 M (6,3 M) | il modello attuale, riferimento |
| B | `config/arch_b_wide.py` | 8 layer × 384, contesto 256 | 33,6 M (14,2 M) | effetto della larghezza |
| C | `config/arch_c_wide_ctx512.py` | 8 layer × 384, contesto 512, batch 16 | 33,7 M (14,2 M) | effetto del contesto più lungo |

Sul Mac B e C richiedono circa 1,6 volte il tempo di A per iterazione; sulla L4 i tempi vanno misurati con la prova.

```bash
cloud/create_vm.sh                                           # se la VM non esiste
cloud/setup_vm.sh                                            # codice, ambiente, dataset
cloud/train_vm.sh test config/arch_c_wide_ctx512.py out-arch-c   # prova del run più pesante: ms/iter e memoria
cloud/train_vm.sh queue                                      # A, B, C uno dopo l'altro, in background
cloud/train_vm.sh status                                     # coda, ultime val loss di ogni run, uso della GPU
cloud/fetch_results.sh out-arch-a out-arch-b out-arch-c      # sul Mac in out-arch-a-gcp, out-arch-b-gcp, out-arch-c-gcp
cloud/delete_vm.sh
```

`queue` scrive l'avanzamento in `~/LLM-lab/queue.log` sulla VM e il log di ogni run nella sua cartella.
Se un run si interrompe, si riprende da solo il suo checkpoint con
`.venv/bin/python train.py config/arch_b_wide.py --out_dir=out-arch-b --init_from=resume` sulla VM.

Confronto sul Mac, a run finiti: val loss finale (direttamente confrontabile, stesso tokenizer e stessi dati),
`experiments/attention.py --stats --out_dir=out-arch-b-gcp`, testo generato, e il fine-tuning Yoda su ciascuna base.

---

## Se qualcosa va storto

| Problema | Soluzione |
|---|---|
| `create_vm.sh`: quota a 0 | la quota `GPUS_ALL_REGIONS` non è (più) approvata: controllala in Console, *IAM e amministrazione → Quote* |
| `ZONE_RESOURCE_POOL_EXHAUSTED` | nessuna L4 libera nella zona: cambia `ZONE` in `cloud/config.sh` (`europe-west4-b` o `-c`) |
| `setup_vm.sh` si ferma su `torch does not see the GPU` | driver non ancora pronto o incompatibile: `gcloud compute ssh ... --command=nvidia-smi` |
| Cade la connessione durante `full` | nessun problema: il training continua, controlla con `status` |
| Training interrotto (VM riavviata, errore) | sulla VM: `cd LLM-lab && .venv/bin/python train.py config/train_tinystories_gpu.py --init_from=resume`; riparte dall'ultimo checkpoint (al massimo 1.000 iterazioni perse) |
| `CUDA out of memory` | aggiungi `--batch_size=16` (cambia però le dinamiche del training) |
| `sample.py` sul Mac: errore in `torch.load` | verifica che `ckpt.pt` sia completo (~230 MB) e riscaricalo con `fetch_results.sh` (prima di cancellare la VM) |

## Riepilogo dei comandi

```bash
cloud/create_vm.sh          # 1. crea la VM (conferma)
cloud/setup_vm.sh           # 2. codice, ambiente, dataset
cloud/train_vm.sh test      # 3a. prova breve + ripresa
cloud/train_vm.sh full      # 3b. training completo in background
cloud/train_vm.sh status    # 3c. avanzamento
cloud/fetch_results.sh      # 4a. pesi e log sul Mac
.venv/bin/python sample.py --out_dir=out-tinystories-gcp --start="Once upon a time"   # 5a. test locale
cloud/delete_vm.sh          # 4b. cancella VM e disco (conferma)

# fine-tuning Yoda, sul Mac
.venv/bin/python data/yoda/prepare.py                                                       # 6a. dati
.venv/bin/python experiments/finetune_init.py --src_dir=out-tinystories-gcp --dst_dir=out-yoda  # 6b. checkpoint di partenza
.venv/bin/python train.py config/finetune_yoda.py                                           # 6c. fine-tuning
.venv/bin/python sample.py --out_dir=out-yoda --start=$'Question: What is the Force?\nYoda:' --max_new_tokens=40  # 6d. prova
```
