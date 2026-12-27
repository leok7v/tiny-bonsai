# tiny-bonsai

Ternary Bonsai 2 2B in one C file, on the CPU. A chat server with a web
page, a SwiftUI app for macOS and iOS, and a speed ladder. No
dependencies beyond the system: C11, pthreads, clang.

## Build and run on macOS

    make run

That builds `bonsai`, downloads the model (409 MB) once, starts the
server and opens http://127.0.0.1:8080, the chat page. The server speaks the
OpenAI `/v1/chat/completions` API, streaming or not, and keeps one
conversation: a follow-up feeds only the new turn.

    make mac            # bonsai-app: the SwiftUI app, built with swiftc
    ./bonsai Ternary-Bonsai-2-2B-PTQ1_0.gguf --ladder
                        # pp512 and tg128 at depth 0, 512, 1K, ...

`make ios` builds the same app for an iPhone with the model inside. Set
`DEVELOPMENT_TEAM` in `project.yml` to your own team first. `make test`
runs `tests.c` in under a minute. `make test-full` adds two long talks,
recall and capitals, with and without a cut, in a few minutes.

Beyond `temperature`, `top_p` and `max_tokens`, a request takes `top_k`,
`presence_penalty`, `frequency_penalty` and `repetition_penalty`. With
`"think": true` the model thinks first, and the reply holds the thought
up to `</think>`. `think_soft` closes the thought at the first new line
after that many tokens, and `think_hard` closes it at that many.
`llm_state_save` and `llm_state_load` keep a long prefix in a file, so
a later prompt that starts with it does not read it again.

A chat that outgrows the context drops its oldest exchanges and goes on.
The system message and the last question stay. `llm_state_load` refuses
a file that an older build saved.

## Files

    bonsai.c      the engine, the llm_ C API, the server, main();
                  -DBLAS uses cblas_sgemm for prefill (Accelerate on
                  Apple, on by default there; OpenBLAS elsewhere)
    bonsai.h      the C API
    bonsai.swift  the app for macOS and iOS
    index.html    the chat page
    tests.c       the tests; it includes bonsai.c
    words.h       the word lists of the long talks of the tests

Build with `-DNO_MAIN` to use `bonsai.c` as a library.

## Build options

    -DBLAS     prefill products go to cblas_sgemm (Accelerate)

On Apple it is on by default. `make FLAGS=` builds without it. The
ternary weights always stay packed in the mapped file. A float copy
would take about 5.5 GB.

On an x86 CPU with AVX-512 VNNI, `-march=native` selects a decode dot
with `vpdpbusd`, the one place with intrinsics. Every other CPU
runs the plain C loop, which clang turns into `sdot` on ARM. On the
Cascade Lake Xeon of the table, the plain C loop decodes at about 6.

## Speed and memory

At depth 0, in tokens a second: pp512 reads a prompt of 512 tokens,
tg128 writes 128 tokens. Memory is the footprint after the run, on top of
the mapped model, 409 MiB for the 2B and 906 MiB for the 4B. A row is the
2B unless it names the 4B.

| device | threads | pp512 plain | pp512 BLAS | tg128 | memory |
|---|--:|--:|--:|--:|--:|
| MacBook Pro, M5 Max | 13 | 295 | 263 | 102.8 | 135 MiB |
| iPhone 16e, A18 | 4 | 44.0 | 129.5 | 12.6 | 98 MiB |
| iPad mini 7, A17 Pro | 4 | 40.6 | 146 | 13.0 | 98 MiB |
| iPad mini 7, A17 Pro, 4B | 4 | 14.6 | 46.3 | 5.1 | 159 MiB |
| iPad mini 6, A15 | 4 | 31.8 | 92.6 | 8.8 | 95 MiB |
| iPhone 12 mini, A14 | 4 | 30.1 | 83.4 | 7.5 | 95 MiB |
| iPhone SE 2, A13 | 4 | 18.4 | 51.6 | 5.5 | 94 MiB |
| Xeon, Cascade Lake, Linux | 3 | 32 | | 13.8 | |

`-DBLAS` is the default on Apple. Each cell is the median of 10
rounds of a Release build. The rounds are 2 runs of 5 after a warm-up
round, the builds in turn, 90 s idle before each run on the phones.
The iPad mini 7 rows are 1 run of 5 for each build, after 30 s idle.
tg128 is the `-DBLAS` build. Decode does not go through BLAS.

`make bench DEVICE=<udid> FLAGS="..."` runs it on a connected device,
and `./bonsai-app --bench 5` on the Mac.

## Credits

The model is
[Ternary Bonsai 2 2B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf)
by [PrismML](https://prismml.com), built on
[Qwen3.5](https://huggingface.co/Qwen) by the Qwen team, Alibaba. The
weights are under the Apache-2.0 license and are not part of this repo.

## License

MIT, see [LICENSE](LICENSE).
