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
`DEVELOPMENT_TEAM` in `project.yml` to your own team first.

## Files

    bonsai.c      the engine, the llm_ C API, the server, main();
                  -DBLAS uses cblas_sgemm for prefill (Accelerate on
                  Apple, on by default there; OpenBLAS elsewhere)
    bonsai.h      the C API
    bonsai.swift  the app for macOS and iOS
    index.html    the chat page

Build with `-DNO_MAIN` to use `bonsai.c` as a library.

## Build options

    -DBLAS     prefill products go to cblas_sgemm (Accelerate)

On Apple it is on by default. `make FLAGS=` builds without it. The
ternary weights always stay packed in the mapped file. A float copy
would take about 5.5 GB.

## Speed and memory

pp512 reads a prompt of 512 tokens and tg128 writes 128 tokens, both
at depth 0, in tokens a second. Memory is the footprint the system
counts against the app after the run, on top of the mapped 409 MiB
model.

iPhone SE, 2nd generation (A13):

| build | pp512 | tg128 | memory |
|---|---|---|---|
| plain | 18.2, 15.3 | 4.5, 4.2 | 83 MiB |
| `-DBLAS`, the default | 45.5, 41.2 | 4.4, 3.0 | 95 MiB |

iPad mini, 6th generation (A15):

| build | pp512 | tg128 | memory |
|---|---|---|---|
| plain | 33.0, 32.3 | 6.7, 6.6 | 83 MiB |
| `-DBLAS`, the default | 94.4, 93.5 | 7.3, 7.4 | 96 MiB |

MacBook Pro, M5 Max, the macOS app, 13 threads, a quick run with no
idle and other work on the GPU:

| build | pp512 | tg128 | memory |
|---|---|---|---|
| plain | 237, 189 | 46.3, 35.2 | 120 MiB |
| `-DBLAS`, the default | 233, 263 | 46.9, 55.1 | 136 MiB |

On the M5 Max the 13 threads of NEON keep up with Accelerate, so the
build makes no clear difference there.

Release build, 4 threads on the phones. Each cell is the median of 5 ladder rounds
after one discarded round, for 2 rounds of the 2 builds in turn. The
devices idled 90 s before each build. The A13 got hot, thermal state
2, so its decode moves with heat more than with the build.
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
