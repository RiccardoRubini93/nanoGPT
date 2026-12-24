"""
Look inside the predictions of a trained GPT: which token comes next, and how likely.

By default it loads the checkpoint in --out_dir (your model); --init_from=gpt2 uses OpenAI GPT-2.
Tokens are always shown quoted, so leading spaces are visible: ' time' and 'time' are different tokens.
In prompts, \\n is turned into a newline (useful for the Yoda format "Question: ...\\nYoda:").

commands:
  next         the most likely next tokens after a prompt
  score        probability of one or more continuations of a prompt
  surprisal    how surprising each token of a sentence is for the model
  compare      next-token distributions after two prompts, side by side
  temperature  the next-token distribution at several temperatures

examples:
  python experiments/probe.py next "Once upon a" --out_dir=out-tinystories-mac
  python experiments/probe.py score "The cat sat on the" " mat" " floor" " moon"
  python experiments/probe.py surprisal "Lily went to the park with her dog."
  python experiments/probe.py compare "The boy was" "The girl was"
  python experiments/probe.py temperature "Once upon a" --temperatures 0.5 1 2
  python experiments/probe.py next "Question: What is the Force?\\nYoda:" --out_dir=out-yoda --csv=next.csv --plot=next.png
"""
import os
import sys
import csv
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lm as L

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"] # categorical, in fixed order


def unescape(text):
    return text.replace('\\n', '\n')


def write_csv(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV salvato in {path}")


def new_plot(width=8, height=4.5):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(width, height))
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='x', color='#e4e3df', lw=0.8)
    ax.set_axisbelow(True)
    return plt, fig, ax


def save_plot(plt, fig, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Grafico salvato in {path}")


# --- commands -------------------------------------------------------------------------------------

def cmd_next(lm, args):
    prompt = unescape(args.prompt)
    ids = lm.prompt_ids(prompt)
    rows, _ = lm.next_token(ids, top_k=args.top_k)
    print(f"prompt: {L.show(prompt)} ({len(ids)} token)\n")
    print(f"{'rank':>4}  {'id':>6}  {'token':<18} {'prob':>8}  {'cumulata':>8}")
    for r in rows:
        print(f"{r['rank']:>4}  {r['id']:>6}  {L.show(r['text']):<18} {r['prob']:>8.4f}  {r['cumulative']:>8.4f}")
    print(f"\nI primi {len(rows)} token coprono il {rows[-1]['cumulative']:.1%} della probabilità.")
    out = [dict(rank=r['rank'], id=r['id'], token=r['text'], prob=r['prob'], cumulative=r['cumulative']) for r in rows]
    if args.csv:
        write_csv(args.csv, out)
    if args.plot:
        plt, fig, ax = new_plot(height=max(3, 0.35 * len(rows) + 1))
        labels = [L.show(r['text']) for r in rows][::-1]
        ax.barh(labels, [r['prob'] for r in rows][::-1], color=COLORS[0], height=0.6)
        for i, r in enumerate(rows[::-1]):
            ax.text(r['prob'], i, f" {r['prob']:.3f}", va='center', fontsize=9)
        ax.set_xlabel("probabilità del prossimo token")
        ax.set_title(f"{lm.name}: dopo {L.show(prompt)[-50:]}", loc='left', fontsize=11)
        save_plot(plt, fig, args.plot)


def cmd_score(lm, args):
    prompt = unescape(args.prompt)
    print(f"prompt: {L.show(prompt)}\n")
    results, out = [], []
    for cont in args.continuations:
        cont = unescape(cont)
        r = lm.score(prompt, cont)
        results.append(r)
        print(f"continuazione {L.show(cont)}: {r['n_tokens']} token")
        print(f"   {'token':<18} {'prob':>9} {'log-prob':>9} {'rank':>6}")
        for t in r['tokens']:
            print(f"   {L.show(t['text']):<18} {t['prob']:>9.5f} {t['logprob']:>9.3f} {t['rank']:>6}")
            out.append(dict(continuation=cont, token=t['text'], id=t['id'], prob=t['prob'],
                            logprob=t['logprob'], rank=t['rank']))
        print(f"   totale: prob {r['prob']:.3e}, log-prob {r['logprob']:.3f}, "
              f"media per token {r['mean_logprob']:.3f}\n")

    print(f"{'continuazione':<24} {'token':>5} {'log-prob':>9} {'media/token':>12} {'prob':>11} {'la parola continua':>19}")
    for r in sorted(results, key=lambda r: -r['logprob']):
        print(f"{L.show(r['continuation']):<24} {r['n_tokens']:>5} {r['logprob']:>9.3f} "
              f"{r['mean_logprob']:>12.3f} {r['prob']:>11.3e} {r['p_word_continues']:>18.1%}")
    print("\nNote:"
          "\n - la probabilità di una sequenza di token include anche parole più lunghe che iniziano allo stesso modo"
          "\n   (' cat' è anche l'inizio di ' cats', ' catch'...): 'la parola continua' è la probabilità che il token"
          "\n   successivo allunghi la parola invece di chiuderla;"
          "\n - continuazioni con un numero diverso di token non sono direttamente confrontabili: guarda anche la media per token;"
          "\n - lo spazio iniziale conta: ' mat' e 'mat' sono token diversi.")
    if args.csv:
        write_csv(args.csv, out)
    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, max(3, 0.45 * len(results) + 1.5)), sharey=True)
        labels = [L.show(r['continuation']) for r in results][::-1]
        for ax, key, title in [(ax1, 'logprob', "log-prob totale"), (ax2, 'mean_logprob', "log-prob media per token")]:
            vals = [r[key] for r in results][::-1]
            ax.barh(labels, vals, color=COLORS[0] if key == 'logprob' else COLORS[1], height=0.6)
            ax.set_title(title, loc='left', fontsize=11)
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='x', color='#e4e3df', lw=0.8)
            ax.set_axisbelow(True)
        fig.suptitle(f"{lm.name}: continuazioni di {L.show(prompt)[-50:]} (più vicino a 0 = più probabile)",
                     x=0.01, ha='left', fontsize=10)
        save_plot(plt, fig, args.plot)


def cmd_surprisal(lm, args):
    text = unescape(args.text)
    r = lm.surprisal(text)
    tokens = r['tokens']
    print(f"testo: {L.show(text)}\nprimo token {L.show(r['first'])}: nessuna previsione (non ha contesto)\n")
    print(f"{'pos':>4}  {'token':<18} {'prob':>9} {'sorpresa (bit)':>15} {'rank':>7}")
    for t in tokens:
        print(f"{t['position']:>4}  {L.show(t['text']):<18} {t['prob']:>9.5f} {t['surprisal_bits']:>15.2f} {t['rank']:>7}")
    total = sum(t['surprisal_bits'] for t in tokens)
    mean = total / len(tokens)
    print(f"\nsorpresa totale {total:.1f} bit, media {mean:.2f} bit/token, perplessità {2 ** mean:.1f}")
    print("(sorpresa = -log2(prob): 1 bit = probabilità 1/2, 10 bit ≈ 1/1000; rank 1 = il token più probabile)")
    if args.csv:
        write_csv(args.csv, [dict(position=t['position'], token=t['text'], id=t['id'], prob=t['prob'],
                                  surprisal_bits=t['surprisal_bits'], rank=t['rank']) for t in tokens])
    if args.plot:
        plt, fig, ax = new_plot(width=max(6, 0.55 * len(tokens) + 2), height=4)
        ax.grid(axis='y', color='#e4e3df', lw=0.8)
        ax.grid(axis='x', visible=False)
        ax.bar(range(len(tokens)), [t['surprisal_bits'] for t in tokens], color=COLORS[0], width=0.7)
        ax.set_xticks(range(len(tokens)), [L.show(t['text']) for t in tokens], rotation=60, ha='right', fontsize=9)
        ax.set_ylabel("sorpresa (bit)")
        ax.set_title(f"{lm.name}: sorpresa per token (media {mean:.2f} bit)", loc='left', fontsize=11)
        save_plot(plt, fig, args.plot)


def cmd_compare(lm, args):
    a, b = unescape(args.prompt_a), unescape(args.prompt_b)
    r = lm.compare(a, b, top_k=args.top_k)
    print(f"A: {L.show(a)}\nB: {L.show(b)}\n")
    print(f"entropia A {r['entropy_a']:.2f} bit, B {r['entropy_b']:.2f} bit")
    print(f"divergenza KL(A||B) {r['kl_a_b']:.3f} bit, KL(B||A) {r['kl_b_a']:.3f} bit (0 = distribuzioni uguali)\n")
    print(f"{'token':<18} {'prob A':>9} {'prob B':>9} {'B - A':>9} {'log2(B/A)':>10}")
    for t in r['tokens']:
        print(f"{L.show(t['text']):<18} {t['prob_a']:>9.4f} {t['prob_b']:>9.4f} {t['diff']:>+9.4f} {t['log2_ratio']:>+10.2f}")
    print(f"\n(i token più probabili di A e di B, primi {args.top_k} per ciascuno; log2(B/A) = +1: due volte più probabile dopo B)")
    if args.csv:
        write_csv(args.csv, [dict(token=t['text'], id=t['id'], prob_a=t['prob_a'], prob_b=t['prob_b'],
                                  diff=t['diff'], log2_ratio=t['log2_ratio']) for t in r['tokens']])
    if args.plot:
        rows = r['tokens'][::-1]
        plt, fig, ax = new_plot(height=max(3, 0.4 * len(rows) + 1.5))
        y = range(len(rows))
        ax.barh([i + 0.2 for i in y], [t['prob_a'] for t in rows], height=0.38, color=COLORS[0], label=f"A: {L.show(a)[-40:]}")
        ax.barh([i - 0.2 for i in y], [t['prob_b'] for t in rows], height=0.38, color=COLORS[1], label=f"B: {L.show(b)[-40:]}")
        ax.set_yticks(list(y), [L.show(t['text']) for t in rows])
        ax.set_xlabel("probabilità del prossimo token")
        ax.legend(frameon=False, loc='lower right')
        ax.set_title(f"{lm.name}: prossimo token dopo A e dopo B", loc='left', fontsize=11)
        save_plot(plt, fig, args.plot)


def cmd_temperature(lm, args):
    prompt = unescape(args.prompt)
    results = lm.temperatures(prompt, temperatures=args.temperatures, top_k=args.top_k)
    print(f"prompt: {L.show(prompt)}\n")
    header = f"{'token':<18}" + "".join(f"{'T=' + format(r['temperature'], 'g'):>10}" for r in results)
    print(header)
    # the temperature does not change the order of the tokens, only how peaked the distribution is
    for i, t in enumerate(results[0]['tokens']):
        print(f"{L.show(t['text']):<18}" + "".join(f"{r['tokens'][i]['prob']:>10.4f}" for r in results))
    print(f"{'entropia (bit)':<18}" + "".join(f"{r['entropy_bits']:>10.2f}" for r in results))
    print("\n(T < 1 concentra la probabilità sui token più probabili, T > 1 la spalma; l'ordine non cambia)")
    if args.csv:
        write_csv(args.csv, [dict(temperature=r['temperature'], entropy_bits=r['entropy_bits'], token=t['text'],
                                  id=t['id'], prob=t['prob']) for r in results for t in r['tokens']])
    if args.plot:
        plt, fig, ax = new_plot(width=max(7, 0.6 * args.top_k + 3), height=4)
        ax.grid(axis='y', color='#e4e3df', lw=0.8)
        ax.grid(axis='x', visible=False)
        n, w = len(results), 0.8 / len(results)
        for k, r in enumerate(results):
            xs = [i - 0.4 + w * (k + 0.5) for i in range(len(r['tokens']))]
            ax.bar(xs, [t['prob'] for t in r['tokens']], width=w * 0.9, color=COLORS[k % len(COLORS)],
                   label=f"T={r['temperature']:g} (entropia {r['entropy_bits']:.2f} bit)")
        ax.set_xticks(range(len(results[0]['tokens'])), [L.show(t['text']) for t in results[0]['tokens']],
                      rotation=45, ha='right')
        ax.set_ylabel("probabilità")
        ax.legend(frameon=False)
        ax.set_title(f"{lm.name}: effetto della temperatura dopo {L.show(prompt)[-40:]}", loc='left', fontsize=11)
        save_plot(plt, fig, args.plot)


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--init_from', default='resume', help="'resume' (checkpoint in --out_dir) or 'gpt2'")
    common.add_argument('--out_dir', default='out-tinystories-gcp', help="folder with ckpt.pt (with --init_from=resume)")
    common.add_argument('--device', default=None, help="cpu, mps or cuda (default: the best available)")
    common.add_argument('--csv', metavar='FILE', help="also save the results as CSV")
    common.add_argument('--plot', metavar='FILE', help="also save a chart (e.g. out.png)")

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('next', parents=[common], help="most likely next tokens")
    p.add_argument('prompt')
    p.add_argument('--top_k', type=int, default=10)
    p = sub.add_parser('score', parents=[common], help="probability of continuations")
    p.add_argument('prompt')
    p.add_argument('continuations', nargs='+', help="one or more, usually starting with a space")
    p = sub.add_parser('surprisal', parents=[common], help="surprisal of every token of a sentence")
    p.add_argument('text')
    p = sub.add_parser('compare', parents=[common], help="next-token distributions after two prompts")
    p.add_argument('prompt_a')
    p.add_argument('prompt_b')
    p.add_argument('--top_k', type=int, default=10)
    p = sub.add_parser('temperature', parents=[common], help="distribution and entropy at several temperatures")
    p.add_argument('prompt')
    p.add_argument('--temperatures', type=float, nargs='+', default=[0.5, 1.0, 2.0])
    p.add_argument('--top_k', type=int, default=10)
    args = parser.parse_args()

    if args.init_from == 'resume' and not os.path.exists(os.path.join(args.out_dir, 'ckpt.pt')):
        sys.exit(f"non trovo {os.path.join(args.out_dir, 'ckpt.pt')}: indica il modello con --out_dir=...")
    lm = L.load(args.init_from, out_dir=args.out_dir, device=args.device)
    print(f"modello: {lm.name} ({lm.device}, contesto {lm.block_size} token)\n")
    commands = dict(next=cmd_next, score=cmd_score, surprisal=cmd_surprisal, compare=cmd_compare,
                    temperature=cmd_temperature)
    try:
        commands[args.command](lm, args)
    except ValueError as e:
        sys.exit(f"errore: {e}")


if __name__ == '__main__':
    main()
