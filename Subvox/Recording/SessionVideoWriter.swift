import AVFoundation

/// Receives timestamped camera buffers on the capture queue. Finish may be called from the UI.
final class SessionVideoWriter: @unchecked Sendable {
    struct Info: Sendable {
        var firstHostSeconds: Double?
        var lastHostSeconds: Double?
        var frames = 0
        var error: String?
    }

    private let url: URL
    private let startUptime: Double
    private let lock = NSLock()
    private var writer: AVAssetWriter?
    private var input: AVAssetWriterInput?
    private var info = Info()
    private var finished = false

    init(url: URL, startUptime: Double) {
        self.url = url
        self.startUptime = startUptime
    }

    func append(_ buffer: CMSampleBuffer, hostSeconds: Double) {
        lock.withLock {
            guard !finished, info.error == nil, hostSeconds >= startUptime,
                  info.lastHostSeconds.map({ hostSeconds > $0 }) ?? true,
                  let image = CMSampleBufferGetImageBuffer(buffer) else { return }
            do {
                if writer == nil {
                    let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
                    let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
                        AVVideoCodecKey: AVVideoCodecType.h264,
                        AVVideoWidthKey: CVPixelBufferGetWidth(image),
                        AVVideoHeightKey: CVPixelBufferGetHeight(image),
                    ])
                    input.expectsMediaDataInRealTime = true
                    guard writer.canAdd(input) else { throw CocoaError(.featureUnsupported) }
                    writer.add(input)
                    guard writer.startWriting() else { throw writer.error ?? CocoaError(.fileWriteUnknown) }
                    writer.startSession(atSourceTime: CMSampleBufferGetPresentationTimeStamp(buffer))
                    self.writer = writer
                    self.input = input
                    info.firstHostSeconds = hostSeconds
                }
                guard let writer, let input else { return }
                guard writer.status == .writing else { throw writer.error ?? CocoaError(.fileWriteUnknown) }
                guard input.isReadyForMoreMediaData else { return }
                guard input.append(buffer) else { throw writer.error ?? CocoaError(.fileWriteUnknown) }
                info.lastHostSeconds = hostSeconds
                info.frames += 1
            } catch {
                info.error = error.localizedDescription
            }
        }
    }

    func stopAcceptingFrames() {
        lock.withLock { finished = true }
    }

    func finish() async -> Info {
        let (writer, snapshot) = lock.withLock {
            finished = true
            if info.frames > 0, info.error == nil, writer?.status == .writing {
                input?.markAsFinished()
            }
            return (writer, info)
        }
        guard let writer, snapshot.frames > 0, snapshot.error == nil else {
            writer?.cancelWriting()
            try? FileManager.default.removeItem(at: url)
            var result = snapshot
            result.error = result.error ?? "No camera frames were recorded."
            return result
        }
        await writer.finishWriting()
        guard writer.status == .completed else {
            try? FileManager.default.removeItem(at: url)
            var result = snapshot
            result.error = writer.error?.localizedDescription ?? "Could not finalize the camera movie."
            return result
        }
        return snapshot
    }
}
