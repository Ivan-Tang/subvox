import Foundation

struct VisualSmoother {
    private struct Region {
        private var filters: [(x: OneEuroFilter, y: OneEuroFilter)] = []

        mutating func filter(_ points: [NormalizedPoint], at time: TimeInterval) -> [NormalizedPoint] {
            if points.count != filters.count {
                filters = Array(repeating: (OneEuroFilter(), OneEuroFilter()), count: points.count)
            }
            return points.indices.map { index in
                let point = points[index]
                let x = filters[index].x.filter(point.x, at: time)
                let y = filters[index].y.filter(point.y, at: time)
                return NormalizedPoint(x: x, y: y)
            }
        }
    }

    private var outerLips = Region()
    private var innerLips = Region()
    private var faceContour = Region()
    private var nose = Region()

    private var lipOpen = OneEuroFilter()
    private var lipWidth = OneEuroFilter()
    private var lipArea = OneEuroFilter()
    private var roundness = OneEuroFilter()
    private var jawDrop = OneEuroFilter()

    mutating func reset() {
        self = Self()
    }

    mutating func filter(_ landmarks: FaceLandmarks) -> FaceLandmarks {
        let time = landmarks.t
        return FaceLandmarks(t: time,
                             outerLips: outerLips.filter(landmarks.outerLips, at: time),
                             innerLips: innerLips.filter(landmarks.innerLips, at: time),
                             faceContour: faceContour.filter(landmarks.faceContour, at: time),
                             nose: nose.filter(landmarks.nose, at: time))
    }

    mutating func filter(_ sample: VisualSample) -> VisualSample {
        let time = sample.t
        return VisualSample(t: time,
                            lipOpen: lipOpen.filter(sample.lipOpen, at: time),
                            lipWidth: lipWidth.filter(sample.lipWidth, at: time),
                            lipArea: lipArea.filter(sample.lipArea, at: time),
                            roundness: roundness.filter(sample.roundness, at: time),
                            jawDrop: jawDrop.filter(sample.jawDrop, at: time))
    }
}
