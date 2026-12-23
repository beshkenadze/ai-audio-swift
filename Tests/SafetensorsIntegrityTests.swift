import Foundation
import Testing

@testable import MLXAudioCore

/// A download cut short of its tensors passed the old "file is non-empty" check; the model
/// then loaded garbage for the missing tensors and produced no text.
struct SafetensorsIntegrityTests {

    @Test func completeFileIsAccepted() throws {
        try withDirectory { dir in
            let url = try write(safetensors([16, 8]), to: dir, as: "a.safetensors")
            #expect(SafetensorsIntegrity.isComplete(at: url))
        }
    }

    @Test func fileCutShortIsRejected() throws {
        try withDirectory { dir in
            let url = try write(safetensors([16, 8]).dropLast(5), to: dir, as: "a.safetensors")
            #expect(!SafetensorsIntegrity.isComplete(at: url))
        }
    }

    @Test func trailingBytesAreTolerated() throws {
        try withDirectory { dir in
            let url = try write(safetensors([16]) + Data([0, 0]), to: dir, as: "a.safetensors")
            #expect(SafetensorsIntegrity.isComplete(at: url))
        }
    }

    @Test func emptyNoiseAndMissingFilesAreRejected() throws {
        try withDirectory { dir in
            let empty = try write(Data(), to: dir, as: "empty.safetensors")
            #expect(!SafetensorsIntegrity.isComplete(at: empty))
            let noise = try write(Data(repeating: 0xFF, count: 64), to: dir, as: "noise.safetensors")
            #expect(!SafetensorsIntegrity.isComplete(at: noise))
            #expect(!SafetensorsIntegrity.isComplete(at: dir.appendingPathComponent("missing.safetensors")))
        }
    }

    @Test func forgedHugeOffsetIsRejectedWithoutOverflow() throws {
        try withDirectory { dir in
            let header = Data(#"{"t":{"dtype":"U8","shape":[1],"data_offsets":[0,18446744073709551615]}}"#.utf8)
            let url = try write(framed(header) + Data([7]), to: dir, as: "a.safetensors")
            #expect(!SafetensorsIntegrity.isComplete(at: url))
        }
    }

    @Test func oneTruncatedFileMakesTheDirectoryIncomplete() throws {
        try withDirectory { dir in
            try write(Data("{}".utf8), to: dir, as: "config.json")
            #expect(!SafetensorsIntegrity.hasCompleteWeights(in: dir, requiredExtension: "safetensors"))

            try write(safetensors([8]), to: dir, as: "encoder.safetensors")
            #expect(SafetensorsIntegrity.hasCompleteWeights(in: dir, requiredExtension: "safetensors"))

            try write(safetensors([8]).dropLast(1), to: dir, as: "decoder.safetensors")
            #expect(!SafetensorsIntegrity.hasCompleteWeights(in: dir, requiredExtension: "safetensors"))
        }
    }

    @Test func resourceOnlyDirectoryNeedsNoSafetensors() throws {
        try withDirectory { dir in
            try write(Data("{}".utf8), to: dir, as: "us_gold.json")
            #expect(SafetensorsIntegrity.hasCompleteWeights(in: dir, requiredExtension: "json"))
        }
    }

    private func withDirectory(_ body: (URL) throws -> Void) throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("safetensors-integrity-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try body(dir)
    }

    @discardableResult
    private func write(_ data: Data, to dir: URL, as name: String) throws -> URL {
        let url = dir.appendingPathComponent(name)
        try data.write(to: url)
        return url
    }

    /// Minimal safetensors: little-endian u64 header length, JSON header, packed tensor bytes.
    private func safetensors(_ tensorBytes: [Int]) -> Data {
        var offset = 0
        var entries = [#""__metadata__":{"format":"mlx"}"#]
        for (index, count) in tensorBytes.enumerated() {
            entries.append(
                #""t\#(index)":{"dtype":"U8","shape":[\#(count)],"data_offsets":[\#(offset),\#(offset + count)]}"#)
            offset += count
        }
        return framed(Data("{\(entries.joined(separator: ","))}".utf8)) + Data(repeating: 7, count: offset)
    }

    private func framed(_ header: Data) -> Data {
        var length = UInt64(header.count).littleEndian
        return Data(bytes: &length, count: 8) + header
    }
}
