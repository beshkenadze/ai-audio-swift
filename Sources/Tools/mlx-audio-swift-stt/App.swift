import Foundation
import HuggingFace
@preconcurrency import MLX
import MLXAudioCore
import MLXAudioSTT

enum AppError: Error, LocalizedError, CustomStringConvertible {
    case inputFileNotFound(String)
    case unsupportedModelRepo(String)
    case missingTextForForcedAlignment
    case streamUnsupportedForForcedAligner
    case invalidGenKwargs(String)
    case dtypeUnsupported(String)
    case serveRequiresSTTModel
    case invalidServeRequest(String)

    var errorDescription: String? { description }

    var description: String {
        switch self {
        case .inputFileNotFound(let path):
            "Input audio file not found: \(path)"
        case .unsupportedModelRepo(let repo):
            "Unsupported STT model repo: \(repo)."
        case .missingTextForForcedAlignment:
            "--text is required when using a forced aligner model."
        case .streamUnsupportedForForcedAligner:
            "--stream is not supported for forced aligner models."
        case .invalidGenKwargs(let value):
            "Invalid --gen-kwargs JSON: \(value)"
        case .dtypeUnsupported(let repo):
            "--dtype is supported only for Parakeet and Nemotron models: \(repo)"
        case .serveRequiresSTTModel:
            "--serve is not supported for forced aligner models."
        case .invalidServeRequest(let line):
            "Expected a JSON object with a \"path\" string, got: \(line)"
        }
    }
}

enum CLIError: Error, CustomStringConvertible {
    case missingValue(String)
    case unknownOption(String)
    case invalidValue(String, String)

    var description: String {
        switch self {
        case .missingValue(let key):
            "Missing value for \(key)"
        case .unknownOption(let key):
            "Unknown option \(key)"
        case .invalidValue(let key, let value):
            "Invalid value for \(key): \(value)"
        }
    }
}

enum OutputFormat: String {
    case txt
    case srt
    case vtt
    case json
}

private struct Segment {
    let text: String
    let start: Double
    let end: Double
    let metadata: [String: Any]
}

private enum LoadedModel {
    case stt(any STTGenerationModel)
    case forcedAligner(Qwen3ForcedAlignerModel)

    var sampleRate: Int {
        switch self {
        case .stt(let model): return model.sampleRate
        case .forcedAligner: return 16000
        }
    }
}

private struct Options {
    var model: String = "mlx-community/Qwen3-ASR-0.6B-4bit"
    var audio: String?
    var outputPath: String?
    var format: OutputFormat = .txt
    var verbose = false
    var maxTokens = 2048
    var language: String? = nil
    var task = "transcribe"
    var chunkDuration: Float = 30.0
    var frameThreshold = 25
    var stream = false
    var prefillStepSize = 2048
    var genKwargsRaw: String? = nil
    var text = ""
    var computeDType: DType? = nil
    var serve = false

    var temperature: Float? = nil
    var topP: Float? = nil
    var topK: Int? = nil
    var minChunkDuration: Float? = nil
    var repetitionPenalty: Float? = nil
    var repetitionContextSize: Int? = nil

    static func parse() throws -> Options {
        var options = Options()

        var it = CommandLine.arguments.dropFirst().makeIterator()
        while let arg = it.next() {
            switch arg {
            case "--model":
                guard let v = it.next() else { throw CLIError.missingValue(arg) }
                options.model = v
            case "--audio":
                guard let v = it.next() else { throw CLIError.missingValue(arg) }
                options.audio = v
            case "--output-path":
                guard let v = it.next() else { throw CLIError.missingValue(arg) }
                options.outputPath = v
            case "--format":
                guard let v = it.next() else { throw CLIError.missingValue(arg) }
                guard let format = OutputFormat(rawValue: v.lowercased()) else {
                    throw CLIError.invalidValue(arg, v)
                }
                options.format = format
            case "--verbose":
                options.verbose = true
            case "--max-tokens":
                guard let v = it.next() else { throw CLIError.missingValue(arg) }
                guard let value = Int(v) else { throw CLIError.invalidValue(arg, v) }
                options.maxTokens = value
            case "--language":
                guard let v = it.next() else { throw CLIError.missingValue(arg) }
                options.language = v
            case "--task":
                guard let v = it.next() else { throw CLIError.missingValue(arg) }
                guard ["transcribe", "translate"].contains(v.lowercased()) else {
                    throw CLIError.invalidValue(arg, v)
                }
                options.task = v.lowercased()
            case "--chunk-duration":
                guard let v = it.next() else { throw CLIError.missingValue(arg) }
                guard let value = Float(v) else { throw CLIError.invalidValue(arg, v) }
                options.chunkDuration = value
            case "--frame-threshold":
                guard let v = it.next() else { throw CLIError.missingValue(arg) }
                guard let value = Int(v) else { throw CLIError.invalidValue(arg, v) }
                options.frameThreshold = value
            case "--stream":
                options.stream = true
            case "--prefill-step-size":
                guard let v = it.next() else { throw CLIError.missingValue(arg) }
                guard let value = Int(v) else { throw CLIError.invalidValue(arg, v) }
                options.prefillStepSize = value
            case "--gen-kwargs":
                guard let v = it.next() else { throw CLIError.missingValue(arg) }
                options.genKwargsRaw = v
            case "--text":
                guard let v = it.next() else { throw CLIError.missingValue(arg) }
                options.text = v
            case "--serve":
                options.serve = true
            case "--dtype":
                guard let v = it.next() else { throw CLIError.missingValue(arg) }
                switch v {
                case "bf16": options.computeDType = .bfloat16
                case "fp16": options.computeDType = .float16
                case "fp32": options.computeDType = .float32
                default: throw CLIError.invalidValue(arg, v)
                }
            case "--help", "-h":
                printUsage()
                exit(0)
            default:
                if options.audio == nil, !arg.hasPrefix("-") {
                    options.audio = arg
                } else {
                    throw CLIError.unknownOption(arg)
                }
            }
        }

        guard options.serve || options.audio?.isEmpty == false else {
            throw CLIError.missingValue("--audio")
        }
        guard options.serve || options.outputPath?.isEmpty == false else {
            throw CLIError.missingValue("--output-path")
        }

        try options.applyGenKwargs()
        return options
    }

    mutating func applyGenKwargs() throws {
        guard let genKwargsRaw, !genKwargsRaw.isEmpty else { return }
        guard let data = genKwargsRaw.data(using: .utf8) else {
            throw AppError.invalidGenKwargs(genKwargsRaw)
        }
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw AppError.invalidGenKwargs(genKwargsRaw)
        }

        for (key, value) in json {
            switch key {
            case "max_tokens":
                if let v = asInt(value) { maxTokens = v }
            case "language":
                if let v = value as? String { language = v }
            case "chunk_duration":
                if let v = asFloat(value) { chunkDuration = v }
            case "min_chunk_duration":
                if let v = asFloat(value) { minChunkDuration = v }
            case "temperature":
                if let v = asFloat(value) { temperature = v }
            case "top_p":
                if let v = asFloat(value) { topP = v }
            case "top_k":
                if let v = asInt(value) { topK = v }
            case "stream":
                if let v = value as? Bool { stream = v }
            case "text":
                if let v = value as? String { text = v }
            case "verbose":
                if let v = value as? Bool { verbose = v }
            case "prefill_step_size":
                if let v = asInt(value) { prefillStepSize = v }
            case "frame_threshold":
                if let v = asInt(value) { frameThreshold = v }
            case "repetition_penalty":
                if let v = asFloat(value) { repetitionPenalty = v }
            case "repetition_context_size":
                if let v = asInt(value) { repetitionContextSize = v }
            default:
                continue
            }
        }
    }

    static func printUsage() {
        let executable = (CommandLine.arguments.first as NSString?)?.lastPathComponent ?? "mlx-audio-swift-stt"
        print(
            """
            Usage:
              \(executable) --audio <path> --output-path <path> [options]

            Description:
              Generate STT transcriptions from audio using repo-id selected models.

            Options:
              --model <repo|path>           Hub repository ID or local checkpoint directory.
                                            Default: mlx-community/Qwen3-ASR-0.6B-4bit
              --audio <path>                Input audio file (required if not passed as trailing arg)
              --output-path <path>          Output path stem (required). Extension is appended from --format.
              --format <txt|srt|vtt|json>   Output format. Default: txt
              --verbose                     Verbose logging
              --max-tokens <int>            Max generated tokens. Default: 2048
              --language <code|name>        Optional language hint. Omit to allow model autodetect when supported
              --task <transcribe|translate> Translate into English instead (Whisper only). Default: transcribe
              --chunk-duration <float>      Chunk duration seconds. Default: 30.0
              --frame-threshold <int>       Accepted for compatibility (currently unused). Default: 25
              --stream                      Stream token output while generating
              --prefill-step-size <int>     Accepted for compatibility (currently unused). Default: 2048
              --gen-kwargs <json>           Additional kwargs JSON.
                                            Recognized keys: max_tokens, language, chunk_duration,
                                            min_chunk_duration, temperature, top_p, top_k,
                                            repetition_penalty (Float, default 1.0 = greedy),
                                            repetition_context_size (Int, default 32),
                                            stream, text, verbose, prefill_step_size,
                                            frame_threshold
              --text <text>                 Alignment text (required for forced aligner models)
              --serve                       Load once, then read WAV paths from stdin; one JSON line each
              --dtype <bf16|fp16|fp32>      Compute dtype for Parakeet and Nemotron. Default: model's (bf16)
              -h, --help                    Show this help
            """
        )
    }
}

@main
enum App {
    static func main() async {
        do {
            let options = try Options.parse()
            // Uncapped MLX can OOM-reboot the machine; set after parsing so --help doesn't touch Metal.
            let ramGB = Int(ProcessInfo.processInfo.physicalMemory >> 30)
            MLX.Memory.memoryLimit = min(18, ramGB * 5 / 8) * 1024 * 1024 * 1024
            try await run(options: options)
        } catch {
            fputs("Error: \(error)\n", stderr)
            Options.printUsage()
            exit(1)
        }
    }

    private static func run(options: Options) async throws {
        var model = try await loadModel(repo: options.model)
        // The generic loader casts weights to bf16; reload through the typed factory instead.
        if let dtype = options.computeDType {
            model = .stt(try await reload(model, repo: options.model, computeDType: dtype))
        }
        if options.serve {
            guard case .stt(let sttModel) = model else { throw AppError.serveRequiresSTTModel }
            try await serve(model: sttModel, options: options)
            return
        }
        let inputURL = resolveURL(path: options.audio!)
        guard FileManager.default.fileExists(atPath: inputURL.path) else {
            throw AppError.inputFileNotFound(inputURL.path)
        }
        let (inputSampleRate, inputAudio) = try loadAudioArray(from: inputURL)
        let audio = try prepareAudioForSTT(inputAudio, inputSampleRate: inputSampleRate, targetSampleRate: model.sampleRate)

        let startTime = CFAbsoluteTimeGetCurrent()

        if options.verbose {
            print("==========")
            print("Audio path: \(inputURL.path)")
            print("Output path: \(options.outputPath!).\(options.format.rawValue)")
            print("Format: \(options.format.rawValue)")
            if inputSampleRate != model.sampleRate {
                print("Resampled audio: \(inputSampleRate) Hz -> \(model.sampleRate) Hz")
            }
            if options.frameThreshold != 25 {
                print("Warning: --frame-threshold is currently ignored by this CLI.")
            }
            if options.prefillStepSize != 2048 {
                print("Warning: --prefill-step-size is currently ignored by this CLI.")
            }
        }

        let output: STTOutput
        switch model {
        case .stt(let sttModel):
            let params = generationParameters(for: sttModel, options: options, verbose: options.verbose)

            if options.stream {
                output = try await runStreaming(model: sttModel, audio: audio, parameters: params)
            } else {
                output = sttModel.generate(audio: audio, generationParameters: params)
            }

        case .forcedAligner(let aligner):
            if options.stream {
                throw AppError.streamUnsupportedForForcedAligner
            }
            guard !options.text.isEmpty else {
                throw AppError.missingTextForForcedAlignment
            }
            let aligned = aligner.generate(
                audio: audio,
                text: options.text,
                language: normalizeLanguage(options.language) ?? "English"
            )
            let promptTps = aligned.totalTime > 0 ? Double(aligned.promptTokens) / aligned.totalTime : 0
            output = STTOutput(
                text: aligned.text,
                segments: aligned.segments,
                language: options.language,
                promptTokens: aligned.promptTokens,
                generationTokens: 0,
                totalTokens: aligned.promptTokens,
                promptTps: promptTps,
                generationTps: 0,
                totalTime: aligned.totalTime,
                peakMemoryUsage: aligned.peakMemoryUsage
            )
        }

        try writeOutput(output, format: options.format, outputPathStem: options.outputPath!)

        if options.verbose {
            let elapsed = CFAbsoluteTimeGetCurrent() - startTime
            print("\n==========")
            print("Saved file to: \(options.outputPath!).\(options.format.rawValue)")
            print(String(format: "Processing time: %.2f seconds", elapsed))
            print(String(format: "Prompt: %d tokens, %.3f tokens-per-sec", output.promptTokens, output.promptTps))
            print(String(format: "Generation: %d tokens, %.3f tokens-per-sec", output.generationTokens, output.generationTps))
            print(String(format: "Peak memory: %.2f GB", output.peakMemoryUsage))
            if !output.text.isEmpty {
                print("Transcription:\n\(output.text.prefix(500))")
            }
        }
    }

    private static func runStreaming(
        model: any STTGenerationModel,
        audio: MLXArray,
        parameters: STTGenerateParameters
    ) async throws -> STTOutput {
        // Voxtral Realtime has a true online streaming session — feed audio as it
        // arrives (480 ms chunks ~ the model's native transcription delay) instead of
        // the whole-buffer `generateStream`.
        if let voxtral = model as? VoxtralRealtimeModel {
            return runVoxtralStreaming(model: voxtral, audio: audio, parameters: parameters)
        }
        // Nemotron has a true online session — feed audio as it arrives instead of the
        // whole-buffer generateStream. The chunked-feed logic lives in the model. A
        // cache-aware session needs NA (frozen) mel normalization; for per-utterance
        // normalization fall through to the generic stream instead of aborting on its
        // precondition. Buffered (Unified) sessions normalize each buffer themselves.
        if let nemotron = model as? NemotronASRModel {
            let norm = nemotron.preprocessConfig.normalize.lowercased()
            if nemotron.isBuffered || norm == "na" || norm == "none" {
                return runNemotronStreaming(model: nemotron, audio: audio, parameters: parameters)
            }
        }

        var finalOutput: STTOutput?
        var streamedText = ""
        var emittedToken = false

        for try await event in model.generateStream(audio: audio, generationParameters: parameters) {
            switch event {
            case .token(let token):
                emittedToken = true
                streamedText += token
                print(token, terminator: "")
                fflush(stdout)
            case .info:
                break
            case .result(let output):
                finalOutput = output
            }
        }

        if emittedToken {
            print()
        }

        if let finalOutput {
            return finalOutput
        }

        return STTOutput(text: streamedText.trimmingCharacters(in: .whitespacesAndNewlines))
    }

    /// Drive Voxtral's streaming transcription from a file, printing each delta live.
    /// The chunked-feed logic lives in `VoxtralRealtimeModel.transcribeStreaming` so other
    /// callers can reuse it; the CLI only renders the deltas.
    private static func runVoxtralStreaming(
        model: VoxtralRealtimeModel,
        audio: MLXArray,
        parameters: STTGenerateParameters
    ) -> STTOutput {
        var emitted = false
        let output = model.transcribeStreaming(audio: audio, generationParameters: parameters) { delta in
            emitted = true
            print(delta, terminator: "")
            fflush(stdout)
        }
        if emitted { print() }
        return output
    }

    /// Drive Nemotron's streaming transcription from a file, printing each delta live.
    /// The chunked-feed logic lives in `NemotronASRModel.transcribeStreaming` so other
    /// callers can reuse it; the CLI only renders the deltas.
    private static func runNemotronStreaming(
        model: NemotronASRModel,
        audio: MLXArray,
        parameters: STTGenerateParameters
    ) -> STTOutput {
        var emitted = false
        let output = model.transcribeStreaming(audio: audio, generationParameters: parameters) { delta in
            emitted = true
            print(delta, terminator: "")
            fflush(stdout)
        }
        if emitted { print() }
        return output
    }

    private static func reload(_ model: LoadedModel, repo: String, computeDType: DType) async throws -> any STTGenerationModel {
        let localDir = resolveURL(path: repo)
        let isLocal = FileManager.default.fileExists(atPath: localDir.appendingPathComponent("config.json").path)
        guard case .stt(let m) = model else { throw AppError.dtypeUnsupported(repo) }
        switch m {
        case is ParakeetModel:
            return isLocal
                ? try ParakeetModel.fromDirectory(localDir, computeDType: computeDType)
                : try await ParakeetModel.fromPretrained(repo, computeDType: computeDType)
        case is NemotronASRModel:
            return isLocal
                ? try NemotronASRModel.fromDirectory(localDir, computeDType: computeDType)
                : try await NemotronASRModel.fromPretrained(repo, computeDType: computeDType)
        default:
            throw AppError.dtypeUnsupported(repo)
        }
    }

    private static func generationParameters(
        for model: any STTGenerationModel, options: Options, verbose: Bool
    ) -> STTGenerateParameters {
        let defaults = model.defaultGenerationParameters
        return STTGenerateParameters(
            maxTokens: options.maxTokens,
            temperature: options.temperature ?? defaults.temperature,
            topP: options.topP ?? defaults.topP,
            topK: options.topK ?? defaults.topK,
            verbose: verbose,
            language: normalizeLanguage(options.language),
            chunkDuration: options.chunkDuration,
            minChunkDuration: options.minChunkDuration ?? defaults.minChunkDuration,
            repetitionPenalty: options.repetitionPenalty ?? defaults.repetitionPenalty,
            repetitionContextSize: options.repetitionContextSize ?? defaults.repetitionContextSize,
            task: options.task
        )
    }

    /// omni-bench process-engine protocol v1: one handshake line `{"ready":true, "protocol":1, "engine", "backend",
    /// "model"}`, then for each request line `{"path", "language"?}` one reply `{"text", "decode_s"}` or `{"error"}`.
    /// Other stdout lines (library logs) may precede the handshake; clients skip lines that are not JSON objects.
    private static func serve(model: any STTGenerationModel, options: Options) async throws {
        func reply(_ object: [String: Any]) throws {
            let json = try JSONSerialization.data(withJSONObject: object)
            print(String(decoding: json, as: UTF8.self))
            fflush(stdout)
        }
        let build = buildInfo()
        try reply([
            "ready": true,
            "protocol": 1,
            "engine": build["engine"] ?? NSNull(),
            "backend": build["backend"] ?? NSNull(),
            "model": [
                "id": options.model,
                "quantization": options.computeDType.map(dtypeName) ?? NSNull(),
                "weights": (try? await weightsURL(repo: options.model))?.path ?? NSNull(),
            ] as [String: Any],
        ])
        while let line = readLine() {
            do {
                guard let request = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
                      let path = request["path"] as? String
                else { throw AppError.invalidServeRequest(line) }
                var requestOptions = options
                if let language = request["language"] as? String { requestOptions.language = language }
                let params = generationParameters(for: model, options: requestOptions, verbose: false)
                let (sampleRate, raw) = try loadAudioArray(from: resolveURL(path: path))
                let audio = try prepareAudioForSTT(raw, inputSampleRate: sampleRate, targetSampleRate: model.sampleRate)
                let start = CFAbsoluteTimeGetCurrent()
                let output = model.generate(audio: audio, generationParameters: params)
                try reply(["text": output.text, "decode_s": CFAbsoluteTimeGetCurrent() - start])
            } catch {
                try reply(["error": "\(error)"])
            }
        }
    }

    /// Engine identity written at build time next to the executable (`<executable>.buildinfo.json`); empty if absent.
    private static func buildInfo() -> [String: Any] {
        guard let executable = Bundle.main.executableURL,
              let data = try? Data(contentsOf: executable.appendingPathExtension("buildinfo.json")),
              let info = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return [:] }
        return info
    }

    private static func dtypeName(_ dtype: DType) -> String {
        switch dtype {
        case .float16: "fp16"
        case .bfloat16: "bf16"
        case .float32: "fp32"
        default: "\(dtype)"
        }
    }

    /// The single safetensors file of the loaded checkpoint, or its directory when there are several.
    /// Fails for checkpoints without safetensors; the handshake then reports no weights.
    private static func weightsURL(repo: String) async throws -> URL {
        let local = resolveURL(path: repo)
        let dir: URL
        if FileManager.default.fileExists(atPath: local.appendingPathComponent("config.json").path) {
            dir = local
        } else if let repoID = Repo.ID(rawValue: repo) {
            dir = try await ModelUtils.resolveOrDownloadModel(repoID: repoID, requiredExtension: "safetensors")
        } else {
            throw AppError.unsupportedModelRepo(repo)
        }
        let weights = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" }
        return weights.count == 1 ? weights[0] : dir
    }

    private static func loadModel(repo: String) async throws -> LoadedModel {
        let lower = repo.lowercased()
        if lower.contains("forcedalign") || lower.contains("forced-align") {
            return .forcedAligner(try await Qwen3ForcedAlignerModel.fromPretrained(repo))
        }
        return .stt(try await STT.loadModel(modelRepo: repo))
    }

    private static func normalizeLanguage(_ language: String?) -> String? {
        guard let trimmed = language?.trimmingCharacters(in: .whitespacesAndNewlines),
              !trimmed.isEmpty else {
            return nil
        }

        switch trimmed.lowercased() {
        case "en", "english":
            return "English"
        default:
            return trimmed
        }
    }

    private static func writeOutput(
        _ output: STTOutput,
        format: OutputFormat,
        outputPathStem: String
    ) throws {
        let segments = extractSegments(output)

        switch format {
        case .txt:
            let url = outputURL(stem: outputPathStem, ext: "txt")
            try output.text.write(to: url, atomically: true, encoding: .utf8)
        case .srt:
            guard let segments else {
                fputs("[WARNING] No segments found, saving as plain text.\n", stderr)
                let url = outputURL(stem: outputPathStem, ext: "txt")
                try output.text.write(to: url, atomically: true, encoding: .utf8)
                return
            }
            let url = outputURL(stem: outputPathStem, ext: "srt")
            try renderSRT(segments: segments).write(to: url, atomically: true, encoding: .utf8)
        case .vtt:
            guard let segments else {
                fputs("[WARNING] No segments found, saving as plain text.\n", stderr)
                let url = outputURL(stem: outputPathStem, ext: "txt")
                try output.text.write(to: url, atomically: true, encoding: .utf8)
                return
            }
            let url = outputURL(stem: outputPathStem, ext: "vtt")
            try renderVTT(segments: segments).write(to: url, atomically: true, encoding: .utf8)
        case .json:
            let url = outputURL(stem: outputPathStem, ext: "json")
            let jsonObject: [String: Any] = [
                "text": output.text,
                "segments": (segments ?? []).map {
                    $0.metadata.merging([
                        "text": $0.text,
                        "start": $0.start,
                        "end": $0.end,
                        "duration": $0.end - $0.start,
                    ]) { _, normalized in normalized }
                },
                "language": output.language as Any,
                "prompt_tokens": output.promptTokens,
                "generation_tokens": output.generationTokens,
                "total_tokens": output.totalTokens,
                "prompt_tps": output.promptTps,
                "generation_tps": output.generationTps,
                "total_time": output.totalTime,
                "peak_memory_usage": output.peakMemoryUsage,
            ]
            let data = try JSONSerialization.data(withJSONObject: jsonObject, options: [.prettyPrinted])
            try data.write(to: url)
        }
    }

    private static func extractSegments(_ output: STTOutput) -> [Segment]? {
        guard let raw = output.segments, !raw.isEmpty else { return nil }
        var segments: [Segment] = []
        segments.reserveCapacity(raw.count)

        for item in raw {
            guard let text = item["text"] as? String,
                  let start = asDouble(item["start"]),
                  let end = asDouble(item["end"])
            else {
                continue
            }
            let metadata = item.filter { JSONSerialization.isValidJSONObject([$0.key: $0.value]) }
            segments.append(Segment(text: text, start: start, end: end, metadata: metadata))
        }

        return segments.isEmpty ? nil : segments
    }

    private static func renderSRT(segments: [Segment]) -> String {
        var lines: [String] = []
        lines.reserveCapacity(segments.count * 4)

        for (idx, seg) in segments.enumerated() {
            lines.append("\(idx + 1)")
            lines.append("\(formatTimestamp(seg.start, forVTT: false)) --> \(formatTimestamp(seg.end, forVTT: false))")
            lines.append(seg.text)
            lines.append("")
        }

        return lines.joined(separator: "\n")
    }

    private static func renderVTT(segments: [Segment]) -> String {
        var lines: [String] = ["WEBVTT", ""]
        lines.reserveCapacity(2 + segments.count * 4)

        for (idx, seg) in segments.enumerated() {
            lines.append("\(idx + 1)")
            lines.append("\(formatTimestamp(seg.start, forVTT: true)) --> \(formatTimestamp(seg.end, forVTT: true))")
            lines.append(seg.text)
            lines.append("")
        }

        return lines.joined(separator: "\n")
    }

    private static func formatTimestamp(_ seconds: Double, forVTT: Bool) -> String {
        let hours = Int(seconds / 3600)
        let minutes = Int((seconds.truncatingRemainder(dividingBy: 3600)) / 60)
        let secs = seconds.truncatingRemainder(dividingBy: 60)
        let base = String(format: "%02d:%02d:%06.3f", hours, minutes, secs)
        return forVTT ? base : base.replacingOccurrences(of: ".", with: ",")
    }

    private static func outputURL(stem: String, ext: String) -> URL {
        let normalizedStem = (stem as NSString).expandingTildeInPath
        let stemExtension = URL(fileURLWithPath: normalizedStem).pathExtension.lowercased()
        let path = stemExtension == ext.lowercased() || !stemExtension.isEmpty
            ? normalizedStem
            : "\(normalizedStem).\(ext)"
        let url: URL
        if path.hasPrefix("/") {
            url = URL(fileURLWithPath: path)
        } else {
            url = URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appendingPathComponent(path)
        }

        let dir = url.deletingLastPathComponent()
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return url
    }

    private static func resolveURL(path: String) -> URL {
        if path.hasPrefix("/") {
            return URL(fileURLWithPath: path)
        }
        return URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appendingPathComponent(path)
    }

    private static func prepareAudioForSTT(
        _ audio: MLXArray,
        inputSampleRate: Int,
        targetSampleRate: Int
    ) throws -> MLXArray {
        let mono = audio.ndim > 1 ? audio.mean(axis: -1) : audio
        guard inputSampleRate != targetSampleRate else {
            return mono
        }

        return try MLXAudioCore.resampleAudio(
            mono,
            from: inputSampleRate,
            to: targetSampleRate
        )
    }
}

private func asInt(_ value: Any?) -> Int? {
    switch value {
    case let v as Int:
        return v
    case let v as Double:
        return Int(v)
    case let v as Float:
        return Int(v)
    case let v as NSNumber:
        return v.intValue
    case let v as String:
        return Int(v)
    default:
        return nil
    }
}

private func asFloat(_ value: Any?) -> Float? {
    switch value {
    case let v as Float:
        return v
    case let v as Double:
        return Float(v)
    case let v as Int:
        return Float(v)
    case let v as NSNumber:
        return v.floatValue
    case let v as String:
        return Float(v)
    default:
        return nil
    }
}

private func asDouble(_ value: Any?) -> Double? {
    switch value {
    case let v as Double:
        return v
    case let v as Float:
        return Double(v)
    case let v as Int:
        return Double(v)
    case let v as NSNumber:
        return v.doubleValue
    case let v as String:
        return Double(v)
    default:
        return nil
    }
}
