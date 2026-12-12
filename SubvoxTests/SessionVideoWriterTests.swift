import AVFoundation
import XCTest
@testable import Subvox

final class SessionVideoWriterTests: XCTestCase {
    func testMovieKeepsCameraTimingAndSessionOffset() async throws {
        let url = FileManager.default.temporaryDirectory.appending(path: "\(UUID()).mov")
        defer { try? FileManager.default.removeItem(at: url) }
        let writer = SessionVideoWriter(url: url, startUptime: 100)
        writer.append(try frame(at: 19.9), hostSeconds: 99.9)
        writer.append(try frame(at: 20), hostSeconds: 100.2)
        writer.append(try frame(at: 20.04), hostSeconds: 100.24)
        writer.append(try frame(at: 20.12), hostSeconds: 100.32)
        writer.stopAcceptingFrames()
        writer.append(try frame(at: 20.16), hostSeconds: 100.36)
        let result = await writer.finish()

        XCTAssertNil(result.error)
        XCTAssertEqual(result.frames, 3)
        XCTAssertEqual(try XCTUnwrap(result.firstHostSeconds) - 100, 0.2, accuracy: 0.001)
        XCTAssertEqual(try XCTUnwrap(result.lastHostSeconds) - 100, 0.32, accuracy: 0.001)

        let asset = AVURLAsset(url: url)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        let range = try await XCTUnwrap(tracks.first).load(.timeRange)
        XCTAssertEqual(range.start.seconds, 0, accuracy: 0.001)
        XCTAssertGreaterThanOrEqual(range.duration.seconds, 0.12)
    }

    private func frame(at seconds: Double) throws -> CMSampleBuffer {
        var pixels: CVPixelBuffer?
        XCTAssertEqual(CVPixelBufferCreate(nil, 64, 64, kCVPixelFormatType_32BGRA, nil, &pixels), noErr)
        let image = try XCTUnwrap(pixels)
        var format: CMVideoFormatDescription?
        XCTAssertEqual(CMVideoFormatDescriptionCreateForImageBuffer(allocator: nil, imageBuffer: image,
                                                                     formatDescriptionOut: &format), noErr)
        var timing = CMSampleTimingInfo(duration: CMTime(value: 1, timescale: 25),
                                        presentationTimeStamp: CMTime(seconds: seconds, preferredTimescale: 600),
                                        decodeTimeStamp: .invalid)
        var buffer: CMSampleBuffer?
        let description = try XCTUnwrap(format)
        XCTAssertEqual(CMSampleBufferCreateReadyWithImageBuffer(allocator: nil, imageBuffer: image,
                                                                formatDescription: description,
                                                                sampleTiming: &timing, sampleBufferOut: &buffer), noErr)
        return try XCTUnwrap(buffer)
    }
}
