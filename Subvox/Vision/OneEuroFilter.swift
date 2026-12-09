import Foundation

struct OneEuroFilter {
    var minCutoff = 1.0
    var beta = 0.5
    var dCutoff = 1.0

    private var previous: (time: TimeInterval, raw: Double, value: Double, derivative: Double)?

    mutating func reset() {
        previous = nil
    }

    mutating func filter(_ raw: Double, at time: TimeInterval) -> Double {
        guard let previous else {
            self.previous = (time, raw, raw, 0)
            return raw
        }
        let dt = time - previous.time
        guard dt > 0 else { return previous.value }

        func smooth(_ input: Double, from last: Double, cutoff: Double) -> Double {
            let alpha = dt / (dt + 1 / (2 * .pi * cutoff))
            return last + alpha * (input - last)
        }

        let derivative = smooth((raw - previous.raw) / dt,
                                from: previous.derivative, cutoff: dCutoff)
        let cutoff = minCutoff + beta * abs(derivative)
        let value = smooth(raw, from: previous.value, cutoff: cutoff)
        self.previous = (time, raw, value, derivative)
        return value
    }
}
