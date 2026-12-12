import AVFoundation
import Observation
import Vision

@MainActor @Observable
final class VisionService {
    private(set) var isRunning = false
    private(set) var isStarting = false
    private(set) var error: String?
    static let historyDuration: TimeInterval = 8

    private(set) var latest: VisualSample?
    private(set) var latestLandmarks: FaceLandmarks?
    private(set) var history: [VisualSample] = []
    private(set) var latestFrameTime: TimeInterval?
    private(set) var faceDetected = false

    @ObservationIgnored private var recent: [VisualSample] = []
    @ObservationIgnored private var camera: LipCamera?
    @ObservationIgnored private var runID: UUID?

    func start() async {
        guard !isRunning, !isStarting else { return }
        let id = UUID()
        runID = id
        isStarting = true
        error = nil
        let allowed = await AVCaptureDevice.requestAccess(for: .video)
        guard runID == id else { return }
        defer { isStarting = false }
        guard allowed else {
            error = "摄像头权限未开启，请在系统设置中允许 Subvox 使用摄像头。"
            return
        }

        let camera = LipCamera { [weak self] time, faceDetected, sample, landmarks in
            Task { @MainActor in
                guard let self, self.runID == id,
                      self.latestFrameTime.map({ $0 < time }) ?? true else { return }
                self.latestFrameTime = time
                self.faceDetected = faceDetected
                self.latest = sample
                self.latestLandmarks = landmarks
                self.history.removeAll { $0.t < time - Self.historyDuration }
                if let sample { self.history.append(sample) }
                self.recent.removeAll { $0.t < time - 2 }
                if let sample, self.recent.last.map({ $0.t < sample.t }) ?? true {
                    self.recent.append(sample)
                }
            }
        }
        self.camera = camera
        let failure = await camera.start()
        guard runID == id else { return }
        error = failure
        isRunning = failure == nil
        if failure != nil { self.camera = nil }
    }

    func stop() {
        runID = nil
        camera?.stop()
        camera = nil
        isStarting = false
        isRunning = false
        faceDetected = false
        latest = nil
        latestLandmarks = nil
        latestFrameTime = nil
        history.removeAll()
        recent.removeAll()
    }

    func toggle() async {
        if isRunning || isStarting { stop() } else { await start() }
    }

    func recordVideo(to writer: SessionVideoWriter) {
        camera?.recordVideo(to: writer)
    }

    /// Interpolates within the buffer and holds the nearest endpoint for up to 250 ms.
    func features(at t: TimeInterval) -> VisualSample? {
        guard t.isFinite, let first = recent.first, let last = recent.last,
              t >= first.t - 0.25, t <= last.t + 0.25 else { return nil }

        var endpoint = t <= first.t ? first : last
        guard t > first.t, t < last.t,
              let upper = recent.firstIndex(where: { $0.t >= t }) else {
            endpoint.t = t
            return endpoint
        }

        let a = recent[upper - 1]
        let b = recent[upper]
        let fraction = (t - a.t) / (b.t - a.t)
        func interpolate(_ start: Double, _ end: Double) -> Double {
            start + (end - start) * fraction
        }
        return VisualSample(t: t, lipOpen: interpolate(a.lipOpen, b.lipOpen),
                            lipWidth: interpolate(a.lipWidth, b.lipWidth),
                            lipArea: interpolate(a.lipArea, b.lipArea),
                            roundness: interpolate(a.roundness, b.roundness),
                            jawDrop: interpolate(a.jawDrop, b.jawDrop))
    }
}

/// The session and Vision request are confined to the same serial queue.
private final class LipCamera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    private static let queue = DispatchQueue(label: "Subvox.Vision")
    private let session = AVCaptureSession()
    private let request = VNDetectFaceLandmarksRequest()
    private var smoother = VisualSmoother()
    private weak var videoWriter: SessionVideoWriter?
    private let receive: @Sendable (TimeInterval, Bool, VisualSample?, FaceLandmarks?) -> Void

    init(receive: @escaping @Sendable (TimeInterval, Bool, VisualSample?, FaceLandmarks?) -> Void) {
        self.receive = receive
    }

    func start() async -> String? {
        await withCheckedContinuation { continuation in
            Self.queue.async {
                continuation.resume(returning: self.startOnQueue())
            }
        }
    }

    func stop() {
        Self.queue.async {
            self.session.stopRunning()
            self.smoother.reset()
        }
    }

    private func startOnQueue() -> String? {
        smoother.reset()
        guard let device = AVCaptureDevice.default(for: .video) else { return "找不到摄像头。" }
        do {
            try configure(device)
        } catch {
            return "无法配置摄像头：\(error.localizedDescription)"
        }
        session.startRunning()
        return session.isRunning ? nil : "无法启动摄像头。"
    }

    func recordVideo(to writer: SessionVideoWriter) {
        Self.queue.async { self.videoWriter = writer }
    }

    private func configure(_ device: AVCaptureDevice) throws {
        session.beginConfiguration()
        defer { session.commitConfiguration() }

        let input = try AVCaptureDeviceInput(device: device)
        let output = AVCaptureVideoDataOutput()
        guard session.canAddInput(input), session.canAddOutput(output) else {
            throw CocoaError(.featureUnsupported)
        }
        session.addInput(input)
        if session.canSetSessionPreset(.vga640x480) {
            session.sessionPreset = .vga640x480
        }
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: Self.queue)
        session.addOutput(output)

        try device.lockForConfiguration()
        defer { device.unlockForConfiguration() }
        if device.activeFormat.videoSupportedFrameRateRanges.contains(where: {
            $0.minFrameRate <= 30 && $0.maxFrameRate >= 30
        }) {
            let duration = CMTime(value: 1, timescale: 30)
            device.activeVideoMinFrameDuration = duration
            device.activeVideoMaxFrameDuration = duration
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput buffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let image = CMSampleBufferGetImageBuffer(buffer) else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(buffer)
        let hostTime = session.synchronizationClock.map {
            CMSyncConvertTime(pts, from: $0, to: CMClockGetHostTimeClock())
        } ?? pts
        let time = CMTimeGetSeconds(hostTime)
        guard time.isFinite else { return }
        videoWriter?.append(buffer, hostSeconds: time)

        do {
            try VNImageRequestHandler(cvPixelBuffer: image, orientation: .up).perform([request])
        } catch {
            receive(time, false, nil, nil)
            return
        }

        guard let face = request.results?.max(by: {
            $0.boundingBox.width * $0.boundingBox.height < $1.boundingBox.width * $1.boundingBox.height
        }) else {
            receive(time, false, nil, nil)
            return
        }

        let landmarks = face.landmarks.map { regions in
            func points(_ region: VNFaceLandmarkRegion2D?) -> [NormalizedPoint] {
                region?.normalizedPoints.map { NormalizedPoint(x: $0.x, y: $0.y) } ?? []
            }
            return FaceLandmarks(t: time, outerLips: points(regions.outerLips),
                                 innerLips: points(regions.innerLips),
                                 faceContour: points(regions.faceContour), nose: points(regions.nose))
        }
        let faceWidth = face.boundingBox.width * Double(CVPixelBufferGetWidth(image))
        let faceHeight = face.boundingBox.height * Double(CVPixelBufferGetHeight(image))
        let sample = landmarks.flatMap {
            Self.measure($0, faceWidth: faceWidth, faceHeight: faceHeight)
        }
        // 标量从原始关键点计算，各自只滤波一次。
        let smoothSample = sample.map { smoother.filter($0) }
        let smoothLandmarks = landmarks.map { smoother.filter($0) }
        receive(time, true, smoothSample, smoothLandmarks)
    }

    private static func measure(_ landmarks: FaceLandmarks, faceWidth: Double,
                                faceHeight: Double) -> VisualSample? {
        let outer = landmarks.outerLips
        guard faceWidth > 0, outer.count >= 3,
              let chin = landmarks.faceContour.min(by: { $0.y < $1.y }),
              let left = outer.min(by: { $0.x < $1.x }),
              let right = outer.max(by: { $0.x < $1.x }) else { return nil }

        // x 已用人脸宽度归一化，将 y 换算成相同单位。
        let yScale = faceHeight / faceWidth
        let lipPoints = landmarks.innerLips.count >= 2 ? landmarks.innerLips : outer
        let lipY = lipPoints.map(\.y)
        let lipOpen = ((lipY.max() ?? 0) - (lipY.min() ?? 0)) * yScale
        let noseY = landmarks.nose.min(by: { $0.y < $1.y })?.y ?? 0.5
        let lipWidth = hypot(right.x - left.x, (right.y - left.y) * yScale)
        var twiceArea = 0.0
        for index in outer.indices {
            let a = outer[index]
            let b = outer[(index + 1) % outer.count]
            twiceArea += a.x * b.y - b.x * a.y
        }

        return VisualSample(t: landmarks.t, lipOpen: lipOpen, lipWidth: lipWidth,
                            lipArea: abs(twiceArea) * yScale / 2,
                            roundness: lipWidth / max(lipOpen, 1e-3),
                            jawDrop: (noseY - chin.y) * yScale)
    }
}
