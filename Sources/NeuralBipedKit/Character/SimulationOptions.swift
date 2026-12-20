import Foundation

/// The world a character is simulated in: solver settings, ground, static terrain boxes and an optional height field.
public struct SimulationOptions: Codable, Sendable, Equatable {
    /// MuJoCo's numerical integrators.
    public enum Integrator: String, Codable, Sendable {
        case euler = "Euler"
        case rk4 = "RK4"
        case implicit
        case implicitFast = "implicitfast"
    }

    /// MuJoCo's friction cone shapes.
    public enum Cone: String, Codable, Sendable {
        /// A pyramid of friction directions (MuJoCo's default); it slips a little under tangential load.
        case pyramidal
        /// A true circular cone; with `impratio` above 1 it holds a planted foot without creeping.
        case elliptic
    }

    /// An infinite ground plane drawn as a finite square.
    public struct Ground: Codable, Sendable, Equatable {
        /// Half the drawn size along x and y, in metres (MuJoCo's plane `size`; collision is infinite).
        public var halfSize: SIMD2<Double>

        public init(halfSize: SIMD2<Double> = SIMD2(12, 12)) {
            self.halfSize = halfSize
        }
    }

    /// A static box in the world, such as a terrain patch the environment can raise or lower.
    public struct TerrainBox: Codable, Sendable, Equatable {
        public var name: String
        public var center: SIMD3<Double>
        public var halfExtents: SIMD3<Double>

        public init(name: String, center: SIMD3<Double>, halfExtents: SIMD3<Double>) {
            self.name = name
            self.center = center
            self.halfExtents = halfExtents
        }
    }

    /// A flat height field whose samples the environment fills in at run time.
    public struct HeightField: Codable, Sendable, Equatable {
        public var elevation: [Double]?
        public var rows: Int
        public var columns: Int
        /// Half the extent along x and y, in metres.
        public var halfSize: SIMD2<Double>
        /// The height of a sample of value 1, in metres.
        public var maxElevation: Double
        /// The depth of the solid base below the surface, in metres.
        public var baseDepth: Double

        public init(rows: Int, columns: Int, halfSize: SIMD2<Double>, maxElevation: Double, baseDepth: Double) {
            self.rows = rows
            self.columns = columns
            self.halfSize = halfSize
            self.maxElevation = maxElevation
            self.baseDepth = baseDepth
        }

        /// The surface height of every sample in metres above the field's origin, as MuJoCo compiles the field: row
        /// by row from the -y edge, so entry `row * columns + column` lies at `samplePosition(row:column:)`.
        /// MuJoCo reads the `elevation` attribute's first row as the +y edge (it is laid out like an image), and
        /// rescales the values to span 0 to 1 (less their minimum, over their range) before scaling by
        /// `maxElevation`. Nil without elevation data or when its count does not match the grid.
        public var surfaceHeights: [Double]? {
            guard let elevation, rows > 1, columns > 1, elevation.count == rows * columns,
                  let low = elevation.min(), let high = elevation.max() else { return nil }
            let range = high - low
            var heights = [Double](repeating: 0, count: elevation.count)
            guard range > 0 else { return heights }
            for row in 0..<rows {
                let source = (rows - 1 - row) * columns
                for column in 0..<columns {
                    heights[row * columns + column] = (elevation[source + column] - low) / range * maxElevation
                }
            }
            return heights
        }

        /// Where sample (`row`, `column`) of `surfaceHeights` lies on the field's x and y axes, in metres from its
        /// origin: columns run along x and rows along y, from minus to plus the half size.
        public func samplePosition(row: Int, column: Int) -> SIMD2<Double> {
            SIMD2(Double(column) * 2 * halfSize.x / Double(max(columns - 1, 1)) - halfSize.x,
                  Double(row) * 2 * halfSize.y / Double(max(rows - 1, 1)) - halfSize.y)
        }
    }

    public var timestep: Double
    public var integrator: Integrator
    public var gravity: SIMD3<Double>
    /// The ground plane; `nil` leaves it out (for a height field only, say).
    public var ground: Ground?
    public var terrainBoxes: [TerrainBox]
    public var heightField: HeightField?
    /// The friction cone; `nil` keeps MuJoCo's default (pyramidal) and writes nothing.
    public var cone: Cone?
    /// The ratio of frictional to normal constraint impedance for elliptic cones; `nil` keeps MuJoCo's 1.
    public var impratio: Double?

    public init(timestep: Double = 1.0 / 120.0, integrator: Integrator = .euler,
                gravity: SIMD3<Double> = SIMD3(0, 0, -9.81), ground: Ground? = Ground(),
                terrainBoxes: [TerrainBox] = [], heightField: HeightField? = nil, cone: Cone? = nil,
                impratio: Double? = nil) {
        self.timestep = timestep
        self.integrator = integrator
        self.gravity = gravity
        self.ground = ground
        self.terrainBoxes = terrainBoxes
        self.heightField = heightField
        self.cone = cone
        self.impratio = impratio
    }

    /// The world for `HumanoidOptions.realistic`, tuned for fidelity: `implicitfast` at 240 Hz, an elliptic friction
    /// cone, and `impratio` 10 so a planted foot holds without creeping.
    ///
    /// `implicitfast` treats joint damping and the servos' velocity gain implicitly, which the realistic humanoid
    /// needs: with its servo damping in the actuators, semi-implicit Euler falls over at 120, 240 and 500 Hz. At
    /// 240 Hz the integration error is half that at 120 Hz (a passive free flight's energy drift falls from 62% to
    /// 35% of its kinetic energy per second) and a contact's 25 ms time constant spans six steps instead of three,
    /// headroom for harder impacts than standing and walking; standing, the push and the foot roll measure the same.
    public static let realistic = SimulationOptions(timestep: 1.0 / 240.0, integrator: .implicitFast, cone: .elliptic,
                                                    impratio: 10)

    /// `realistic` at 120 Hz, for speed: half the cost per simulated second, and it passes the same standing, push
    /// and foot-roll tests.
    public static let realisticFast = SimulationOptions(timestep: 1.0 / 120.0, integrator: .implicitFast,
                                                        cone: .elliptic, impratio: 10)

    /// The world the Python reference builds: 120 Hz semi-implicit Euler, a 12 m plane and a 3 × 3 grid of
    /// 0.56 m terrain patches sunk just below the ground.
    public static let reference: SimulationOptions = {
        var boxes: [TerrainBox] = []
        for (index, (x, y)) in [(-0.6, -0.6), (0.0, -0.6), (0.6, -0.6), (-0.6, 0.0), (0.0, 0.0), (0.6, 0.0),
                                (-0.6, 0.6), (0.0, 0.6), (0.6, 0.6)].enumerated() {
            boxes.append(TerrainBox(name: String(format: "terrain_patch_%02d", index), center: SIMD3(x, y, -0.055),
                                    halfExtents: SIMD3(0.28, 0.28, 0.045)))
        }
        return SimulationOptions(timestep: 0.0083333333, terrainBoxes: boxes)
    }()
}
