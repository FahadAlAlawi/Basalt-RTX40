// Written by tools/flags/gen.py from data/flags.toml: edit the table and run it again.
#define BASALT_BENCH_HELP_RUN \
    "  -t LIST            decode fixtures, any of conv,struct,prose,grammar (grammar is opt-in: runs conv.ids\n" \
    "                     with a multi-field JSON-object schema and --grammar on unless overridden); they\n" \
    "                     always run in that order, because draft state carries across requests: one fixture\n" \
    "                     alone does not match a full run\n" \
    "  -p LIST            prefill depths in tokens (16384,32768,65536,131072; 32k style also accepted)\n" \
    "  -r N               repetitions of the whole set (default 1); with N > 1 the table shows mean +- stddev\n" \
    "                     and the first repetition is the cold one\n" \
    "  --concurrency N    run N copies of each selected decode fixture or prefill depth concurrently (default 1);\n" \
    "                     for example: basalt-bench --model FILE -t conv -p 16k -r 3 --concurrency 4.\n" \
    "                     Each repetition runs the selected cases; quality and KLD, when selected with -t or -p,\n" \
    "                     run separately. N > 1 needs a performance run and cannot be used with --community.\n" \
    "                     Sets --max-running N unless supplied explicitly; it must be at least N and the engine\n" \
    "                     must actually provide N slots.\n" \
    "  --quality FILE     the quality suite against a stored BF16 .safetensors reference: KLD / top-1 / PPL\n" \
    "                     with conversation-level bootstrap error bars. Alone it runs only the quality suite;\n" \
    "                     with -p / -t it runs after them\n" \
    "  --smoke            quality suite: fixed smoke slice (every 20th conversation shorter than 5000 tokens)\n" \
    "  --quality-top K    quality suite: top-K ids written per row by the engine (default 256, 1..256)\n" \
    "  --quality-role R   quality suite: rows to score: assistant (default), other, or all\n" \
    "  --quality-max-context N  quality suite: --max-context N for the engine (unless overridden after --)\n" \
    "                     and skip conversations longer than N (default 5120)\n" \
    "  --quality-boot B   quality suite: conversation bootstrap resamples, fixed seed 0 (default 2000)\n" \
    "  --kld [N]          the wikitext KLD gate on N chunks (default 20): PPL / KLD / top-1 against --kld-base,\n" \
    "                     through the decode path, adaptation off, --spec 5. Alone it runs\n" \
    "                     only the gate; with -p / -t it runs after them\n" \
    "  --kld-base FILE    llama.cpp KL-divergence base for the wikitext KLD gate\n" \
    "  --kld-t T          tokens per verify window in the wikitext KLD gate (default 3)\n" \
    "  --seed N           sampling seed (N >= 1) sent with every decode request, so the sampled fixtures\n" \
    "                     (conv, prose) give the same text on every run; without it each request is seeded\n" \
    "                     from the clock\n"
#define BASALT_BENCH_HELP_COMMUNITY \
    "  --community        not available in Basalt-RTX40: upstream Basalt's fixed preset \"community-1\" for its public\n" \
    "                     benchmark table (Blackwell cards, rows from upstream's own main branch). This fork keeps\n" \
    "                     benchmark results local and does not submit them upstream; the flag is refused.\n" \
    "                     Run basalt-bench without --community, or use the offline benchmark (docs/offline-benchmark.md)\n" \
    "  --submitter NAME   upstream community-row field; not used in Basalt-RTX40 (see --community)\n" \
    "  --notes TEXT       upstream community-row field; not used in Basalt-RTX40 (see --community)\n" \
    "  --community-dir DIR  upstream community-row folder; not used in Basalt-RTX40 (see --community)\n"
#define BASALT_BENCH_HELP_HARDWARE \
    "  --hardware         measure and print this machine's CPU, RAM read speed and, per GPU, PCIe link and\n" \
    "                     host-to-device copy speed (the machine report of the offline benchmark), then exit; no model, no engine\n"
#define BASALT_BENCH_HELP_ENGINE \
    "  --model FILE       a .basalt model file\n" \
    "  --config FILE      read the model, GPUs and engine flags from a single-model serve config (needs Python).\n" \
    "                     Command-line flags win. Cannot be used with --model, --community or --hardware\n" \
    "  --gpu A,B,..|all   the GPUs, as for the server and the engine (default: GPU 0 alone); --gpu-mode MODE and\n" \
    "                     --gpu-share A,B,.. as for the engine (two or more GPUs need a mode; --community takes all three). Every\n" \
    "                     other --flag is an engine flag, passed on as given (same names as `basalt`; the engine\n" \
    "                     rejects a bad one at startup); --print-command shows the command and exits\n" \
    "  --engine BIN       engine binary (default: basalt beside this program, else the build's)\n" \
    "  --set \"F V ...\"    FLAG VALUE pairs that replace or add engine arguments (repeatable)\n" \
    "  --spec N           speculation window for the engine (--spec N, e.g. 7; also --spec after --); without it\n" \
    "                     the engine default (speculation with the pack drafter, window 8); --spec 0 is a\n" \
    "                     plain-decode baseline\n"
#define BASALT_BENCH_HELP_OUTPUT \
    "  -o md|json         a markdown table (default), or the full detail as JSON on stdout: per-repetition\n" \
    "                     values, tokens, drafted, accepted, ms/window, verify ms by window width, GPU names,\n" \
    "                     driver, clocks, model, expert tiers, engine arguments, lossy flags\n" \
    "  --power-label W    the power limit to print. With --community, give the system limit in watts for an integrated GPU.\n" \
    "                     Omit this option for discrete cards in community runs\n" \
    "  --logs DIR         keep the engine log, the draft log and the quality rows there\n" \
    "  --no-windows       do not ask the engine for the per-window log (no window statistics)\n"
