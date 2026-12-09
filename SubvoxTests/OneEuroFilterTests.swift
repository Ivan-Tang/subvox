import XCTest
@testable import Subvox

final class OneEuroFilterTests: XCTestCase {
    func testReducesTailVarianceOfNoisyConstant() {
        var filter = OneEuroFilter()
        let input = (0..<120).map { $0.isMultiple(of: 2) ? 1.05 : 0.95 }
        let output = input.enumerated().map { index, value in
            filter.filter(value, at: Double(index) / 30)
        }

        func variance(_ values: ArraySlice<Double>) -> Double {
            let mean = values.reduce(0, +) / Double(values.count)
            return values.reduce(0) { $0 + pow($1 - mean, 2) } / Double(values.count)
        }

        let tail = output.suffix(60)
        XCTAssertLessThan(variance(tail), variance(input.suffix(60)) * 0.1)
        XCTAssertEqual(tail.reduce(0, +) / Double(tail.count), 1, accuracy: 0.005)
    }

    func testResetStartsWithFreshValueAndDerivative() {
        var filter = OneEuroFilter()
        _ = filter.filter(0, at: 10)
        _ = filter.filter(4, at: 10.1)
        filter.reset()

        var fresh = OneEuroFilter()
        XCTAssertEqual(filter.filter(2, at: 0), 2)
        _ = fresh.filter(2, at: 0)
        XCTAssertEqual(filter.filter(1, at: 0.03), fresh.filter(1, at: 0.03))
    }

    func testFollowsStepWithin200Milliseconds() {
        var filter = OneEuroFilter()
        _ = filter.filter(0, at: 0)
        let output = (1...6).map { filter.filter(1, at: Double($0) / 30) }
        XCTAssertGreaterThanOrEqual(output[5], 0.9)
    }

    func testLandmarkCountChangeResetsOnlyThatRegion() {
        var smoother = VisualSmoother()
        let first = NormalizedPoint(x: 0, y: 1)
        let second = NormalizedPoint(x: 1, y: 0)
        _ = smoother.filter(FaceLandmarks(t: 0, outerLips: [first], innerLips: [],
                                          faceContour: [], nose: [first, second]))
        let next = smoother.filter(FaceLandmarks(t: 1.0 / 30, outerLips: [second, first],
                                                 innerLips: [], faceContour: [], nose: [second, first]))

        XCTAssertEqual(next.outerLips, [second, first])
        var reference = OneEuroFilter()
        _ = reference.filter(0, at: 0)
        let expected = reference.filter(1, at: next.t)
        XCTAssertEqual(next.nose[0].x, expected, accuracy: 1e-12)
        XCTAssertEqual(next.nose[0].y, 1 - expected, accuracy: 1e-12)
        XCTAssertEqual(next.nose[1].x, 1 - expected, accuracy: 1e-12)
        XCTAssertEqual(next.nose[1].y, expected, accuracy: 1e-12)
    }

    func testVisualScalarsHaveIndependentFilterState() {
        var smoother = VisualSmoother()
        let initial = VisualSample(t: 0, lipOpen: 0, lipWidth: 1, lipArea: 2,
                                   roundness: 3, jawDrop: 4)
        let next = VisualSample(t: 1.0 / 30, lipOpen: 1, lipWidth: 3, lipArea: 5,
                                roundness: 7, jawDrop: 9)
        XCTAssertEqual(smoother.filter(initial), initial)
        let filtered = smoother.filter(next)
        XCTAssertEqual(filtered.t, next.t)
        let fields: [KeyPath<VisualSample, Double>] = [
            \.lipOpen, \.lipWidth, \.lipArea, \.roundness, \.jawDrop
        ]
        for field in fields {
            var reference = OneEuroFilter()
            _ = reference.filter(initial[keyPath: field], at: initial.t)
            XCTAssertEqual(filtered[keyPath: field], reference.filter(next[keyPath: field], at: next.t))
        }
        smoother.reset()
        XCTAssertEqual(smoother.filter(next), next)
    }
}
