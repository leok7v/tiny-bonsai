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

## Credits

The model is
[Ternary Bonsai 2 2B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf)
by [PrismML](https://prismml.com), built on
[Qwen3.5](https://huggingface.co/Qwen) by the Qwen team, Alibaba. The
weights are under the Apache-2.0 license and are not part of this repo.

## License

MIT, see [LICENSE](LICENSE).
