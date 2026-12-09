import Foundation

struct NormalizedPoint: Sendable, Hashable {
    let x: Double
    let y: Double
}

/// 仅用于内存预览。坐标相对 Vision 人脸框，原点在左下角。
struct FaceLandmarks: Sendable, Hashable {
    let t: TimeInterval
    let outerLips: [NormalizedPoint]
    let innerLips: [NormalizedPoint]
    let faceContour: [NormalizedPoint]
    let nose: [NormalizedPoint]
}
