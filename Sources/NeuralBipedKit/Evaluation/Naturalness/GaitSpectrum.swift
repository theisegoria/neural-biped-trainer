import Accelerate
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
    private let transform: Transform
    private let window: [Double]

    /// A transform for signals of `count` samples `timestep` seconds apart.
    init(count: Int, timestep: Double) {
        self.count = count
        self.timestep = timestep
        let n = Double(max(count, 1))
        transform = Transform(count: count)
        // A Hann window keeps strong low-frequency motion from leaking into the high bins.
        window = (0..<count).map { 0.5 - 0.5 * cos(2 * Double.pi * Double($0) / n) }
    }

    /// The power of `signal` (mean removed, windowed) above `cutoff` hertz and over every non-zero frequency.
    func power(_ signal: [Double], cutoff: Double) -> Power {
        guard signal.count == count, count >= 4, timestep > 0 else { return Power() }
        let mean = signal.reduce(0, +) / Double(count)
        let x = (0..<count).map { (signal[$0] - mean) * window[$0] }
        let bins = transform.bins(x)
        let resolution = 1 / (Double(count) * timestep)
        var result = Power()
        for k in 1...(count / 2) {
            let re = bins.real[k], im = bins.imaginary[k]
            let p = re * re + im * im
            result.total += p
            if Double(k) * resolution > cutoff { result.high += p }
        }
        return result
    }

    /// Reuse one plan per episode across every action and torque channel.
    /// A recording can stop at any frame, so never round its DFT length to fit an FFT.
    private enum Transform {
        typealias DFT = vDSP.DiscreteFourierTransform<Double>
        typealias Split = (real: [Double], imaginary: [Double])
        case native(DFT, zeros: [Double])
        case bluestein(forward: DFT, inverse: DFT, chirp: Split, kernel: Split)
        case direct(cosines: [Double], sines: [Double])

        init(count: Int) {
            if count >= 16, let plan = try? DFT(count: count, direction: .forward, transformType: .complexComplex, ofType: Double.self) {
                self = .native(plan, zeros: [Double](repeating: 0, count: count))
                return
            }
            // Bluestein's identity expresses an N-point DFT through a convolution.
            // Only the convolution is padded. The output bins still represent k/(N*dt).
            if count >= 16, count <= 1 << 30 {
                let size = 1 << (Int.bitWidth - (2 * count - 2).leadingZeroBitCount)
                if let forward = try? DFT(count: size, direction: .forward, transformType: .complexComplex, ofType: Double.self),
                   let inverse = try? DFT(count: size, direction: .inverse, transformType: .complexComplex, ofType: Double.self) {
                    var real = [Double](repeating: 0, count: size), imaginary = real
                    for j in 0..<count {
                        let phase = Double.pi * Double((j * j) % (2 * count)) / Double(count)
                        real[j] = cos(phase)
                        imaginary[j] = sin(phase)
                        if j > 0 {
                            real[size - j] = real[j]
                            imaginary[size - j] = imaginary[j]
                        }
                    }
                    let chirp: Split = (Array(real.prefix(count)), Array(imaginary.prefix(count)))
                    var kernel = forward.transform(real: real, imaginary: imaginary)
                    // vDSP's inverse is unnormalised. Pay this cost once for the entire episode.
                    let scale = 1 / Double(size)
                    for j in 0..<size {
                        kernel.real[j] *= scale
                        kernel.imaginary[j] *= scale
                    }
                    self = .bluestein(forward: forward, inverse: inverse, chirp: chirp, kernel: kernel)
                    return
                }
            }
            // Very short signals and systems where Accelerate could not create a plan.
            self = .direct(cosines: (0..<count).map { cos(2 * .pi * Double($0) / Double(count)) },
                           sines: (0..<count).map { sin(2 * .pi * Double($0) / Double(count)) })
        }

        /// Only squared magnitudes of the positive-frequency bins are consumed.
        func bins(_ x: [Double]) -> Split {
            switch self {
            case let .native(plan, zeros):
                return plan.transform(real: x, imaginary: zeros)
            case let .bluestein(forward, inverse, chirp, kernel):
                var real = [Double](repeating: 0, count: kernel.real.count), imaginary = real
                for i in x.indices {
                    real[i] = x[i] * chirp.real[i]
                    imaginary[i] = -x[i] * chirp.imaginary[i]
                }
                var product = forward.transform(real: real, imaginary: imaginary)
                for i in real.indices {
                    let a = product.real[i], b = product.imaginary[i]
                    product.real[i] = a * kernel.real[i] - b * kernel.imaginary[i]
                    product.imaginary[i] = a * kernel.imaginary[i] + b * kernel.real[i]
                }
                inverse.transform(inputReal: product.real, inputImaginary: product.imaginary,
                                  outputReal: &real, outputImaginary: &imaginary)
                // The final unit-magnitude chirp would only rotate the phase.
                return (real, imaginary)
            case let .direct(cosines, sines):
                var real = [Double](repeating: 0, count: x.count / 2 + 1), imaginary = real
                for k in 1...(x.count / 2) {
                    var re = 0.0, im = 0.0, index = 0
                    for sample in x {
                        re += sample * cosines[index]
                        im -= sample * sines[index]
                        index += k
                        if index >= x.count { index -= x.count }
                    }
                    real[k] = re
                    imaginary[k] = im
                }
                return (real, imaginary)
            }
        }
    }
}
