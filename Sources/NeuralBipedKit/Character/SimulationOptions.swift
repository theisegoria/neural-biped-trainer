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
    }

    public var timestep: Double
    public var integrator: Integrator
    public var gravity: SIMD3<Double>
    /// The ground plane; `nil` leaves it out (for a height field only, say).
    public var ground: Ground?
    public var terrainBoxes: [TerrainBox]
    public var heightField: HeightField?

    public init(timestep: Double = 1.0 / 120.0, integrator: Integrator = .euler,
                gravity: SIMD3<Double> = SIMD3(0, 0, -9.81), ground: Ground? = Ground(),
                terrainBoxes: [TerrainBox] = [], heightField: HeightField? = nil) {
        self.timestep = timestep
        self.integrator = integrator
        self.gravity = gravity
        self.ground = ground
        self.terrainBoxes = terrainBoxes
        self.heightField = heightField
    }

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
