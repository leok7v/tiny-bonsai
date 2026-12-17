import SwiftUI
#if os(macOS)
import AppKit
#endif

struct Message: Identifiable {
    let id = UUID()
    let role: String
    var content: String
}

func now() -> Double {
    return ProcessInfo.processInfo.systemUptime
}

func stamp() -> String {
    let format = DateFormatter()
    format.dateFormat = "yyyy-MM-dd-HHmmss"
    return format.string(from: Date())
}

func folder(_ name: String) -> URL {
    let base = FileManager.default.urls(for: .applicationSupportDirectory,
                                        in: .userDomainMask)[0]
    let url = base.appendingPathComponent("bonsai/" + name)
    try? FileManager.default.createDirectory(
        at: url, withIntermediateDirectories: true)
    return url
}

func append(_ text: String, to url: URL) {
    if !FileManager.default.fileExists(atPath: url.path) {
        FileManager.default.createFile(atPath: url.path, contents: nil)
    }
    if let handle = try? FileHandle(forWritingTo: url) {
        _ = try? handle.seekToEnd()
        try? handle.write(contentsOf: Data(text.utf8))
        try? handle.close()
    }
}

func modelPath() -> String {
    let name = "Ternary-Bonsai-2-2B-PTQ1_0"
    let local = FileManager.default.currentDirectoryPath + "/\(name).gguf"
    return Bundle.main.path(forResource: name, ofType: "gguf") ?? local
}

func footprint() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(
        MemoryLayout<task_vm_info_data_t>.stride /
        MemoryLayout<natural_t>.stride)
    let result = withUnsafeMutablePointer(to: &info) { pointer in
        pointer.withMemoryRebound(to: integer_t.self,
                                  capacity: Int(count)) { raw in
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), raw,
                      &count)
        }
    }
    return result == KERN_SUCCESS ?
           Double(info.phys_footprint) / 1_073_741_824 : 0
}

func thermal() -> String {
    var glyph = ""
    switch ProcessInfo.processInfo.thermalState {
    case .fair: glyph = "  ♨️"
    case .serious: glyph = "  🥵"
    case .critical: glyph = "  🔥"
    default: glyph = ""
    }
    return glyph
}

struct Diag {
    let url: URL

    init() {
        let dir = folder("diag")
        let manager = FileManager.default
        let keys: [URLResourceKey] = [.contentModificationDateKey]
        url = dir.appendingPathComponent("current.txt")
        if manager.fileExists(atPath: url.path) {
            try? manager.moveItem(
                at: url, to: dir.appendingPathComponent(stamp() + ".txt"))
        }
        let files = (try? manager.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: keys)) ?? []
        for file in files {
            let values = try? file.resourceValues(forKeys: Set(keys))
            let date = values?.contentModificationDate ?? Date()
            if Date().timeIntervalSince(date) > 86_400 {
                try? manager.removeItem(at: file)
            }
        }
    }

    func say(_ line: String) {
        append(stamp() + " " + line + "\n", to: url)
    }
}

final class Sink {
    let engine: OpaquePointer
    let deliver: (String, Int32) -> Void
    var first = 0.0
    var laid: Int32 = 0

    init(_ engine: OpaquePointer,
         _ deliver: @escaping (String, Int32) -> Void) {
        self.engine = engine
        self.deliver = deliver
    }

    func arrive(_ text: String) {
        let position = llm_position(engine)
        if first == 0 {
            first = now()
            laid = position
        }
        deliver(text, position)
    }
}

@Observable
final class Chat {
    var messages: [Message] = []
    var status = ""
    var log = ""
    var busy = false
    var position: Int32 = 0
    var tokens = 0
    var pp = 0.0
    var tg = 0.0
    let engine: OpaquePointer?
    let megabytes = ((try? FileManager.default.attributesOfItem(
        atPath: modelPath())[.size] as? Int) ?? 0) / 1_048_576
    let diag = Diag()
    var transcript = folder("transcripts")
        .appendingPathComponent(stamp() + ".md")
    var pipe: Pipe?

    init() {
        let start = now()
        engine = llm_open(modelPath(), 8192, 0)
        if let engine {
            diag.say(String(format: "open %@ %.2f s, %d threads",
                            modelPath(), now() - start,
                            llm_threads(engine)))
        } else {
            diag.say("cannot open \(modelPath())")
        }
        status = engine == nil ? "cannot open \(modelPath())" : line()
        if let index = CommandLine.arguments.firstIndex(of: "--bench") {
            let rest = Array(CommandLine.arguments.dropFirst(index + 1))
            bench(Double(rest.first ?? "") ?? 0,
                  rest.count > 1 ? rest[1] : "0", now() - start)
        }
    }

    func line() -> String {
        return String(format: "⇄ %d  💬 %d 🐏 %dMB + %dMB t/s: %.0f/%.1f",
                      position, tokens, megabytes, Int(footprint() * 1024),
                      pp, tg) + thermal()
    }

    func bench(_ idle: Double, _ depths: String, _ open: Double) {
        let pipe = Pipe()
        let console = dup(STDOUT_FILENO)
        dup2(pipe.fileHandleForWriting.fileDescriptor, STDOUT_FILENO)
        pipe.fileHandleForReading.readabilityHandler = { handle in
            let data = handle.availableData
            data.withUnsafeBytes { bytes in
                _ = write(console, bytes.baseAddress, bytes.count)
            }
            let text = String(decoding: data, as: UTF8.self)
            DispatchQueue.main.async { self.log += text }
        }
        self.pipe = pipe
        busy = true
        if let engine {
            Thread.detachNewThread {
                let activity = ProcessInfo.processInfo.beginActivity(
                    options: [.userInitiated, .latencyCritical],
                    reason: "bench")
                Thread.sleep(forTimeInterval: idle)
                print(String(format: "bench open %.2f s, footprint %d MiB",
                             open, Int(footprint() * 1024)))
                let status = llm_ladder(engine, depths, 5, 600)
                print(String(format: "bench done, footprint %d MiB, " +
                             "thermal %d", Int(footprint() * 1024),
                             ProcessInfo.processInfo.thermalState.rawValue))
                fflush(stdout)
                ProcessInfo.processInfo.endActivity(activity)
                exit(status)
            }
        }
    }

    func send(_ text: String) {
        if let engine, !busy {
            messages.append(Message(role: "user", content: text))
            append("## user\n\n\(text)\n\n", to: transcript)
            let history = messages
            messages.append(Message(role: "assistant", content: ""))
            busy = true
            Thread.detachNewThread { self.reply(engine, history) }
        }
    }

    func reply(_ engine: OpaquePointer, _ history: [Message]) {
        let roles = history.map { message in strdup(message.role) }
        let contents = history.map { message in strdup(message.content) }
        let before = llm_position(engine)
        let start = now()
        let sink = Sink(engine) { text, position in
            DispatchQueue.main.async { self.stream(text, position) }
        }
        var request = llm_reply(
            temperature: 0.7, top_p: 0.8, top_k: 0, presence_penalty: 0,
            frequency_penalty: 0, repetition_penalty: 1, think: false,
            think_soft: 0, think_hard: 0, limit: 2048,
            sink: { context, text, length in
                let sink = Unmanaged<Sink>.fromOpaque(context!)
                    .takeUnretainedValue()
                let bytes = UnsafeRawBufferPointer(start: text,
                                                   count: Int(length))
                sink.arrive(String(decoding: bytes, as: UTF8.self))
                return true
            },
            context: Unmanaged.passUnretained(sink).toOpaque())
        let made = llm_chat(engine, roles.map { role in UnsafePointer(role) },
                            contents.map { text in UnsafePointer(text) },
                            Int32(history.count), &request)
        let end = now()
        roles.forEach { role in free(role) }
        contents.forEach { text in free(text) }
        let fed = sink.laid - 1 - (sink.laid > before ? before : 0)
        DispatchQueue.main.async {
            self.finish(made, prompt: Int(fed),
                        reading: sink.first - start, writing: end - sink.first)
        }
    }

    func stream(_ text: String, _ at: Int32) {
        messages[messages.count - 1].content += text
        position = at
        tokens += 1
        status = line()
    }

    func finish(_ made: Int32, prompt: Int, reading: Double,
                writing: Double) {
        let answer = messages[messages.count - 1].content
        pp = reading > 0 ? Double(prompt) / reading : pp
        tg = writing > 0 && made > 1 ? Double(made - 1) / writing : tg
        tokens = Int(max(made, 0))
        position = engine.map { engine in llm_position(engine) } ?? 0
        status = made < 0 ? "context full: press New" : line()
        busy = false
        append("## assistant\n\n\(answer)\n\n", to: transcript)
        diag.say(String(format: "turn prompt %d, reply %d, pp %.1f, " +
                        "tg %.1f, ctx %d, %.2f GB", prompt, made, pp, tg,
                        position, footprint()))
    }

    func restart() {
        if !busy {
            messages = []
            tokens = 0
            transcript = folder("transcripts")
                .appendingPathComponent(stamp() + ".md")
            status = line()
        }
    }
}

struct ContentView: View {
    let chat: Chat
    @State private var input = ""

    var body: some View {
        VStack(spacing: 0) {
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 8) {
                        if !chat.log.isEmpty {
                            Text(chat.log)
                                .font(.system(size: 11, design: .monospaced))
                        }
                        ForEach(chat.messages) { message in
                            bubble(message).id(message.id)
                        }
                    }
                    .padding()
                }
                .onChange(of: chat.messages.last?.content) { _, _ in
                    if let last = chat.messages.last {
                        proxy.scrollTo(last.id, anchor: .bottom)
                    }
                }
            }
            HStack {
                TextField("Message", text: $input, axis: .vertical)
                    .lineLimit(1...5)
                    .onSubmit(send)
                Button("Send", action: send).disabled(chat.busy)
                Button("New") { chat.restart() }.disabled(chat.busy)
            }
            .padding(8)
            Text(chat.status)
                .font(.footnote)
                .foregroundStyle(.secondary)
                .monospacedDigit()
                .lineLimit(1)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 12)
                .padding(.bottom, 4)
        }
        #if os(macOS)
        .frame(minWidth: 640, minHeight: 480)
        #endif
    }

    func bubble(_ message: Message) -> some View {
        let user = message.role == "user"
        return Text(message.content)
            .textSelection(.enabled)
            .padding(8)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(user ? Color.blue.opacity(0.12) :
                               Color.gray.opacity(0.12))
            .clipShape(RoundedRectangle(cornerRadius: 6))
    }

    func send() {
        let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        input = ""
        if !text.isEmpty { chat.send(text) }
    }
}

@main
struct Bonsai: App {
    @State private var chat = Chat()

    init() {
        #if os(macOS)
        NSApplication.shared.setActivationPolicy(.regular)
        NSApplication.shared.applicationIconImage = NSImage(
            contentsOfFile: FileManager.default.currentDirectoryPath +
                            "/icon.png")
        NSApplication.shared.activate(ignoringOtherApps: true)
        #endif
    }

    var body: some Scene {
        WindowGroup("Bonsai") { ContentView(chat: chat) }
    }
}
