import Foundation

/// 一帧唇部几何特征。时间戳为 host time，单位为秒。
struct VisualSample: Codable, Hashable, Sendable {
    var t: TimeInterval
    var lipOpen: Double
    var lipWidth: Double
    var lipArea: Double
    var roundness: Double
    var jawDrop: Double
}
