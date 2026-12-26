# Training su Google Cloud (1× NVIDIA L4)

Script per addestrare il modello TinyStories su una VM `g2-standard-4` (1× L4, ~0,68 €/h on-demand)
nel progetto `d-one-deploy-mark1`, zona `europe-west4-a`. Le impostazioni sono in `cloud/config.sh`.
Tutti gli script si lanciano **dal Mac, dalla radice del repo**.
Guida completa passo passo, con l'output atteso e il test di inferenza sul Mac: [`ISTRUZIONI.md`](ISTRUZIONI.md).

| Passo | Comando | Cosa fa | Durata stimata |
|---|---|---|---|
| 1 | `cloud/create_vm.sh` | controlla la quota GPU e crea la VM (chiede conferma) | ~1 min + driver al primo avvio |
| 2 | `cloud/setup_vm.sh` | copia il codice (archivio, niente push), crea `.venv`, prepara TinyStories | ~15–20 min |
| 3a | `cloud/train_vm.sh test` | 200 iterazioni + ripresa fino a 300: misura ms/iter | pochi minuti |
| 3b | `cloud/train_vm.sh full` | training completo in background (24.000 iterazioni) | ~15–30 min (stima) |
| 3c | `cloud/train_vm.sh status` | ultime righe del log, uso GPU, in corso o terminato | — |
| — | `cloud/train_vm.sh queue` | confronto di architetture: run A, B, C uno dopo l'altro (`ISTRUZIONI.md`, sezione 7) | da misurare |
| 4 | `cloud/fetch_results.sh` | scarica `ckpt.pt` e `train.log` in `out-tinystories-gcp/` | ~1 min |
| 5 | `cloud/delete_vm.sh` | cancella VM e disco (chiede conferma) e verifica che non resti nulla | ~1 min |

**Costo atteso:** ~1 ora di VM, cioè meno di 1 €. **La VM accesa costa ~16 € al giorno:**
non dimenticare il passo 5.

## Cosa cambia rispetto al Mac
Niente in `train.py`: `config/train_tinystories_gpu.py` riusa la config del Mac (stesso modello e
iperparametri) e imposta `device='cuda'`, `dtype='bfloat16'`, `compile=True`.
Su CUDA si attivano anche AdamW fused, TF32 e il trasferimento asincrono dei batch.

- Con `compile=True` le chiavi del checkpoint hanno il prefisso `_orig_mod.`: `sample.py` lo rimuove già.
- Il checkpoint (pesi in fp32) funziona sul Mac: `sample.py --out_dir=out-tinystories-gcp`.
- Il valore `mfu` nel log è calcolato rispetto a una A100: per la L4 va moltiplicato per ~2,6.

## Se qualcosa va storto
- **Connessione SSH caduta durante `full`:** il training continua; controlla con `status`.
- **VM interrotta:** il checkpoint viene salvato ogni 1.000 iterazioni. Si riprende con
  `.venv/bin/python train.py config/train_tinystories_gpu.py --init_from=resume` sulla VM.
- **Errore di memoria GPU:** riduci `batch_size` (la L4 ha 24 GB, ne servono molti meno).
