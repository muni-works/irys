// irys-ffi mesh-ingest harness: two boxes on the studio floor, accumulated
// progressively into an IOSurface, one box moved (TLAS only), PNGs out.
// Args: output directory.
import Foundation
import IOSurface
import CoreGraphics
import ImageIO

let out = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "."
let w = 480, h = 360
guard let ctx = irys_context_create() else { print("skip: \(String(cString: irys_last_error()))"); exit(0) }

// unit cube, corner at the origin, flat shaded
let p: [Float] = [0,0,0, 1,0,0, 1,1,0, 0,1,0, 0,0,1, 1,0,1, 1,1,1, 0,1,1]
let idx: [UInt32] = [0,2,1, 0,3,2, 4,5,6, 4,6,7, 0,1,5, 0,5,4, 1,2,6, 1,6,5, 2,3,7, 2,7,6, 3,0,4, 3,4,7]
var mats = [IrysMaterialDesc(base_color: (0.9, 0.25, 0.03), metallic: 0, roughness: 0.45, transmission: 0),
            IrysMaterialDesc(base_color: (0.75, 0.76, 0.78), metallic: 0.9, roughness: 0.3, transmission: 0)]
func xf(_ x: Float, _ y: Float, _ z: Float) -> [Float] { [1,0,0,x, 0,1,0,y, 0,0,1,z] }
let scene: OpaquePointer? = p.withUnsafeBufferPointer { pp in idx.withUnsafeBufferPointer { ip in
    var meshes = [IrysMeshDesc(positions: pp.baseAddress, normals: nil, vertex_count: 8, indices: ip.baseAddress, index_count: idx.count, material: 0),
                  IrysMeshDesc(positions: pp.baseAddress, normals: nil, vertex_count: 8, indices: ip.baseAddress, index_count: idx.count, material: 1)]
    let im: [UInt32] = [0, 1]
    let ix = xf(-1.6, 0, 0) + xf(0.6, 0, 0)
    return irys_scene_from_meshes(ctx, &meshes, 2, &mats, 2, im, ix, 2, UInt32(w), UInt32(h), IRYS_FLOOR, nil)
}}
guard let scene else { print("from_meshes: \(String(cString: irys_last_error()))"); exit(1) }
let eye: [Double] = [3.5, -5.0, 3.0], target: [Double] = [0, 0.5, 0.5], up: [Double] = [0, 0, 1]
guard irys_scene_set_look_at(scene, eye, target, up, 40) == 0 else { print("look_at: \(String(cString: irys_last_error()))"); exit(1) }

let props: [IOSurfacePropertyKey: Any] = [.width: w, .height: h, .bytesPerElement: 4, .pixelFormat: 0x5247_4241]
guard let surface = IOSurface(properties: props) else { print("IOSurface failed"); exit(1) }
let sp = Unmanaged.passUnretained(surface).toOpaque()

func save(_ name: String) {
    surface.lock(options: .readOnly, seed: nil)
    defer { surface.unlock(options: .readOnly, seed: nil) }
    let cs = CGColorSpace(name: CGColorSpace.sRGB)!
    let ctxg = CGContext(data: surface.baseAddress, width: w, height: h, bitsPerComponent: 8,
                         bytesPerRow: surface.bytesPerRow, space: cs,
                         bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
    let img = ctxg.makeImage()!
    let url = URL(fileURLWithPath: "\(out)/\(name).png") as CFURL
    let d = CGImageDestinationCreateWithURL(url, "public.png" as CFString, 1, nil)!
    CGImageDestinationAddImage(d, img, nil); CGImageDestinationFinalize(d)
}
func mean() -> Double {
    surface.lock(options: .readOnly, seed: nil); defer { surface.unlock(options: .readOnly, seed: nil) }
    let b = surface.baseAddress.assumingMemoryBound(to: UInt8.self)
    var s = 0.0
    for y in 0..<h { for x in 0..<w { s += Double(b[y * surface.bytesPerRow + 4 * x]) } }
    return s / Double(w * h)
}

var t0 = Date()
for _ in 0..<16 {
    guard irys_scene_accumulate_iosurface(scene, sp, 8) == 0 else { print("accumulate: \(String(cString: irys_last_error()))"); exit(1) }
}
print(String(format: "16 × 8 spp: %.1f ms/call, samples %d, mean R %.1f", Date().timeIntervalSince(t0) * 1000 / 16, irys_scene_sample_count(scene), mean()))
save("mesh_a")
let moved = xf(-1.6, 0, 0) + xf(0.6, -1.2, 0.8)
t0 = Date()
guard irys_scene_set_transforms(scene, moved, 2) == 0 else { print("set_transforms: \(String(cString: irys_last_error()))"); exit(1) }
print(String(format: "set_transforms %.1f ms, samples now %d", Date().timeIntervalSince(t0) * 1000, irys_scene_sample_count(scene)))
for _ in 0..<16 { _ = irys_scene_accumulate_iosurface(scene, sp, 8) }
print("after move: samples \(irys_scene_sample_count(scene))")
save("mesh_b")

// Transparent background (compositing): misses carry alpha 0.
// look up a little so the sky is in frame (the floor runs to the horizon)
_ = irys_scene_set_look_at(scene, [3.5, -5.0, 0.6], [0, 0.5, 1.6], up, 40)
guard irys_scene_set_render_options(scene, 1, 1.0, 0) == 0 else { print("options: \(String(cString: irys_last_error()))"); exit(1) }
for _ in 0..<16 { _ = irys_scene_accumulate_iosurface(scene, sp, 8) }
do {
    surface.lock(options: .readOnly, seed: nil); defer { surface.unlock(options: .readOnly, seed: nil) }
    let b = surface.baseAddress.assumingMemoryBound(to: UInt8.self)
    var clear = 0, solid = 0
    for y in 0..<h { for x in 0..<w { let a = b[y * surface.bytesPerRow + 4 * x + 3]; if a == 0 { clear += 1 } else if a == 255 { solid += 1 } } }
    save("mesh_c")
    print("transparent: \(clear) clear px, \(solid) opaque px of \(w * h)")
}
