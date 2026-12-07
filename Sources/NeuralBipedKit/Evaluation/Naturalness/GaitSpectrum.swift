import Foundation

/// Spectral power of control signals, for the jitter metrics: how much of a signal's variation lies above a cutoff
/// frequency.
struct GaitSpectrum {
    /// Power above and in total, summed over channels.
    struct Power {
        var high = 0.0
        var total = 0.0

        mutating func add(_ other: Power) {
            high += other.high
            total += other.total
        }

        /// `high / total`, or 0 for a signal with no variation.
        var highFraction: Double { total > 1e-18 ? high / total : 0 }
    }

    let count: Int
    let timestep: Double
    private let cosines: [Double]
    private let sines: [Double]
    private let window: [Double]

    /// A transform for signals of `count` samples `timestep` seconds apart.
    init(count: Int, timestep: Double) {
        self.count = count
        self.timestep = timestep
        let n = Double(max(count, 1))
        cosines = (0..<count).map { cos(2 * Double.pi * Double($0) / n) }
        sines = (0..<count).map { sin(2 * Double.pi * Double($0) / n) }
        // A Hann window keeps strong low-frequency motion from leaking into the high bins.
        window = (0..<count).map { 0.5 - 0.5 * cos(2 * Double.pi * Double($0) / n) }
    }

    /// The power of `signal` (mean removed, windowed) above `cutoff` hertz and over every non-zero frequency.
    func power(_ signal: [Double], cutoff: Double) -> Power {
        guard signal.count == count, count >= 4, timestep > 0 else { return Power() }
        let mean = signal.reduce(0, +) / Double(count)
        let x = (0..<count).map { (signal[$0] - mean) * window[$0] }
        var result = Power()
        let resolution = 1 / (Double(count) * timestep)
        for k in 1...(count / 2) {
            var re = 0.0, im = 0.0, index = 0
            for n in 0..<count {
                re += x[n] * cosines[index]
                im -= x[n] * sines[index]
                index += k
                if index >= count { index -= count }
            }
            let p = re * re + im * im
            result.total += p
            if Double(k) * resolution > cutoff { result.high += p }
        }
        return result
    }
}
