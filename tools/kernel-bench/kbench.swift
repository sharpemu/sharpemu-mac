// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
//
// kbench: times translated Gen5 compute kernels (and hand-edited variants of them) on the device
// with synthetic inputs of game size, and checks that every variant writes the same bytes as the
// first file. Usage:
//   kbench --groups X,Y,Z --tg X,Y,Z [--reps N] [--passes P] [--set key=value ...] a.metal b.metal ...
// Keys (--set): table.<i>=<u32> (flattened-table word), push.<i>=<u32>, buf<i>=<fill>, tex.<name>=WxHxL,
// fmt.<name>=<rgba16f|rgba8|r32f|rg16f|rgba32f>, mask.bits=<n> (set bits per uint-texture word), seed=<n>,
// fc.<index>=<u32> (function constant), umax.<name>=<n> (uint textures: values below n instead of masks).
// Fills: f01 (floats 0..1), zero, seq (word i = i), tiles:<count>:<stride> (word i = i*stride % count),
// small:<n> (ints below n), mixed (floats -1..1 every word).
import Foundation
import Metal

struct Field { let id: Int; let count: Int; let type: String; let name: String }

func fail(_ s: String) -> Never { FileHandle.standardError.write((s + "\n").data(using: .utf8)!); exit(2) }

var groups = MTLSize(width: 1, height: 1, depth: 1)
var tg = MTLSize(width: 64, height: 1, depth: 1)
var reps = 4, passes = 7
var sets: [String: String] = [:]
var files: [String] = []
var args = Array(CommandLine.arguments.dropFirst())
func size3(_ s: String) -> MTLSize { let p = s.split(separator: ",").map { Int($0)! }; return MTLSize(width: p[0], height: p[1], depth: p[2]) }
while !args.isEmpty {
    let a = args.removeFirst()
    switch a {
    case "--groups": groups = size3(args.removeFirst())
    case "--tg": tg = size3(args.removeFirst())
    case "--reps": reps = Int(args.removeFirst())!
    case "--passes": passes = Int(args.removeFirst())!
    case "--set": let kv = args.removeFirst().split(separator: "=", maxSplits: 1); sets[String(kv[0])] = String(kv[1])
    default: files.append(a)
    }
}
guard !files.isEmpty else { fail("usage") }
let device: MTLDevice = MTLCreateSystemDefaultDevice()!
let queue: MTLCommandQueue = device.makeCommandQueue()!
let seed = UInt64(sets["seed"] ?? "1")!

struct Rng { var s: UInt64; mutating func next() -> UInt32 { s = s &* 6364136223846793005 &+ 1442695040888963407; return UInt32(truncatingIfNeeded: s >> 33) }
    mutating func unit() -> Float { Float(next() & 0xFFFFFF) / Float(0x1000000) } }

func parseStruct(_ src: String) -> [Field] {
    guard let r = src.range(of: "struct Gen5StageResources\n{") else { fail("no Gen5StageResources") }
    let body = src[r.upperBound...].prefix { $0 != "}" }
    var out: [Field] = []
    let re = try! NSRegularExpression(pattern: #"^\s*(?:array<(.+), (\d+)>|(.+?)) (\w+) \[\[id\((\d+)\)\]\];"#, options: [.anchorsMatchLines])
    let s = String(body)
    for m in re.matches(in: s, range: NSRange(s.startIndex..., in: s)) {
        func g(_ i: Int) -> String? { let rr = m.range(at: i); return rr.location == NSNotFound ? nil : String(s[Range(rr, in: s)!]) }
        let type = g(1) ?? g(3)!
        out.append(Field(id: Int(g(5)!)!, count: Int(g(2) ?? "1")!, type: type, name: g(4)!))
    }
    return out
}

func fillWords(_ p: UnsafeMutablePointer<UInt32>, _ n: Int, _ spec: String, _ rng: inout Rng) {
    let parts = spec.split(separator: ":").map(String.init)
    for i in 0..<n {
        switch parts[0] {
        case "zero": p[i] = 0
        case "seq": p[i] = UInt32(i)
        case "tiles": let c = Int(parts[1])!, st = Int(parts[2])!; p[i] = UInt32((i * st) % c)
        case "small": p[i] = rng.next() % UInt32(parts[1])!
        case "mixed": p[i] = (rng.unit() * 2 - 1).bitPattern
        case "const": p[i] = UInt32(parts[1])!
        default: p[i] = rng.unit().bitPattern
        }
    }
}

// One set of inputs, rebuilt identically (same seed) for every verification run.
final class Inputs {
    var buffers: [String: MTLBuffer] = [:]
    var textures: [String: [MTLTexture]] = [:]
    var samplers: [MTLSamplerState] = []
    var table: MTLBuffer, push: MTLBuffer, step: MTLBuffer
    var bufferBytes: [Int: UInt32] = [:]
    init(_ fields: [Field]) {
        var rng = Rng(s: seed)
        let tableWords = 512
        table = device.makeBuffer(length: tableWords * 4, options: .storageModeShared)!
        let tp = table.contents().bindMemory(to: UInt32.self, capacity: tableWords)
        for i in 0..<tableWords { let r = rng.unit().bitPattern; tp[i] = sets["table.\(i)"].map { UInt32($0)! } ?? (sets["table"] == "zero" ? 0 : r) }
        push = device.makeBuffer(length: 256 * 4, options: .storageModeShared)!
        let pp = push.contents().bindMemory(to: UInt32.self, capacity: 256)
        for i in 0..<256 { pp[i] = UInt32(sets["push.\(i)"] ?? "0")! }
        step = device.makeBuffer(length: 4096, options: .storageModeShared)!
        memset(step.contents(), 0, 4096)
        for f in fields {
            if f.type.contains("sampler") {
                for e in 0..<f.count {
                    let d = MTLSamplerDescriptor(); d.minFilter = .linear; d.magFilter = .linear; d.mipFilter = .linear
                    d.sAddressMode = .clampToEdge; d.tAddressMode = .clampToEdge; d.rAddressMode = .clampToEdge
                    if sets["sampler.\(e).compare"] != nil { d.compareFunction = .lessEqual }
                    d.supportArgumentBuffers = true
                    samplers.append(device.makeSamplerState(descriptor: d)!)
                }
            } else if f.type.contains("uint*") && !f.type.contains("atomic") {
                for e in 0..<f.count {
                    let key = f.count > 1 || f.name.hasPrefix("buffers") ? "buf\(e)" : "buf" + f.name.replacingOccurrences(of: "buffer_", with: "")
                    if f.name == "flattened_table" { continue }
                    let bytes = Int(sets[key + ".bytes"] ?? "4194304")!
                    let b = device.makeBuffer(length: bytes, options: .storageModeShared)!
                    fillWords(b.contents().bindMemory(to: UInt32.self, capacity: bytes / 4), bytes / 4, sets[key] ?? "f01", &rng)
                    buffers[key] = b
                    bufferBytes[Int(key.dropFirst(3))!] = UInt32(bytes)
                }
            } else if f.type.contains("texture") || f.type.contains("depth") {
                var list: [MTLTexture] = []
                for e in 0..<f.count {
                    let key = "\(f.name).\(e)"
                    let d = MTLTextureDescriptor()
                    let dims = (sets["tex." + key] ?? sets["tex." + f.name] ?? (f.name.contains("cube") ? "128x128x6" : f.type.contains("depth") ? "1024x1024x4" : f.type.contains("3d") ? "64x64x32" : "1920x1080x3")).split(separator: "x").map { Int($0)! }
                    d.width = dims[0]; d.height = dims[1]
                    let isArray = f.type.contains("_array"), is3d = f.type.contains("3d")
                    d.textureType = is3d ? .type3D : isArray ? .type2DArray : .type2D
                    if isArray { d.arrayLength = dims[2] }
                    if is3d { d.depth = dims[2] }
                    let isUint = f.type.contains("<uint"), isDepth = f.type.contains("depth"), isWrite = f.type.contains("access::write")
                    let fmtName = sets["fmt." + key] ?? sets["fmt." + f.name] ?? "rgba16f"
                    d.pixelFormat = isDepth ? .depth32Float : isUint ? (sets["ufmt." + f.name] == "rgba32u" ? .rgba32Uint : sets["ufmt." + f.name] == "rgba8u" ? .rgba8Uint : .r32Uint) : ["rgba8": .rgba8Unorm, "r32f": .r32Float, "rg16f": .rg16Float, "rgba32f": .rgba32Float, "rgb10a2": .rgb10a2Unorm, "r16f": .r16Float, "rg11b10f": .rg11b10Float][fmtName] ?? .rgba16Float
                    d.usage = isWrite ? [.shaderWrite, .shaderRead] : .shaderRead
                    d.storageMode = isDepth ? .private : .shared
                    let t = device.makeTexture(descriptor: d)!
                    if !isWrite {
                        let w = d.width, h = d.height, layers = max(d.arrayLength, d.depth)
                        let bpp = d.pixelFormat == .rgba16Float || d.pixelFormat == .rg11b10Float ? 8 : (d.pixelFormat == .rgba32Float || d.pixelFormat == .rgba32Uint) ? 16 : 4
                        var px = [UInt8](repeating: 0, count: w * h * bpp)
                        for l in 0..<layers {
                            px.withUnsafeMutableBytes { raw in
                                let n = w * h * bpp
                                if isUint || isDepth {
                                    let u = raw.bindMemory(to: UInt32.self)
                                    for i in 0..<(n / 4) {
                                        if isDepth { u[i] = (0.3 + 0.6 * rng.unit()).bitPattern }
                                        else if let c = sets["uconst." + f.name] { u[i] = UInt32(c)! }
                                        else if let umax = sets["umax." + f.name] { u[i] = rng.next() % UInt32(umax)! }
                                        else { let bits = Int(sets["mask.bits"] ?? "2")!; var m: UInt32 = 0; for _ in 0..<bits { m |= 1 << (rng.next() % 32) }
                                            // a tile's pixels share their light masks (screen tiles of 8x8)
                                            let x = i % w, y = i / w; if x % 8 != 0 || y % 8 != 0 { m = 0xFFFF_FFFF }; u[i] = m }
                                    }
                                    if !isDepth && sets["umax." + f.name] == nil && sets["uconst." + f.name] == nil {
                                        // copy the tile's first word over the tile
                                        for i in 0..<(n / 4) { let x = i % w, y = i / w; u[i] = u[(y / 8 * 8) * w + (x / 8 * 8)] }
                                    }
                                } else if bpp == 8 {
                                    let u = raw.bindMemory(to: UInt16.self)
                                    for i in 0..<(n / 2) { u[i] = Float16(rng.unit()).bitPattern }
                                } else if bpp == 16 {
                                    let u = raw.bindMemory(to: Float.self)
                                    for i in 0..<(n / 4) { u[i] = rng.unit() }
                                } else {
                                    let u = raw.bindMemory(to: UInt32.self)
                                    for i in 0..<(n / 4) { u[i] = d.pixelFormat == .r32Float ? rng.unit().bitPattern : rng.next() }
                                }
                            }
                            if isDepth {
                                let staging = device.makeBuffer(bytes: px, length: px.count, options: .storageModeShared)!
                                let cb = queue.makeCommandBuffer()!, bl = cb.makeBlitCommandEncoder()!
                                bl.copy(from: staging, sourceOffset: 0, sourceBytesPerRow: w * bpp, sourceBytesPerImage: w * h * bpp, sourceSize: MTLSize(width: w, height: h, depth: 1), to: t, destinationSlice: l, destinationLevel: 0, destinationOrigin: MTLOrigin())
                                bl.endEncoding(); cb.commit(); cb.waitUntilCompleted()
                            } else {
                                t.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, slice: is3d ? 0 : l, withBytes: px, bytesPerRow: w * bpp, bytesPerImage: w * h * bpp)
                                if is3d { t.replace(region: MTLRegionMake3D(0, 0, l, w, h, 1), mipmapLevel: 0, slice: 0, withBytes: px, bytesPerRow: w * bpp, bytesPerImage: w * h * bpp) }
                            }
                        }
                    }
                    list.append(t)
                }
                textures[f.name] = list
            }
        }
    }
    func outputHash() -> String {
        var h: UInt64 = 0xcbf29ce484222325
        func mix(_ p: UnsafeRawPointer, _ n: Int) { let b = p.bindMemory(to: UInt8.self, capacity: n); for i in 0..<n { h = (h ^ UInt64(b[i])) &* 0x100000001b3 } }
        for k in buffers.keys.sorted() { let b = buffers[k]!; mix(b.contents(), b.length) }
        for k in textures.keys.sorted() where k.hasPrefix("storage") {
            for t in textures[k]! { let bpp = t.pixelFormat == .rgba16Float ? 8 : t.pixelFormat == .rgba32Float ? 16 : 4
                var px = [UInt8](repeating: 0, count: t.width * t.height * bpp)
                t.getBytes(&px, bytesPerRow: t.width * bpp, from: MTLRegionMake2D(0, 0, t.width, t.height), mipmapLevel: 0); mix(px, px.count) }
        }
        return String(format: "%016llx", h)
    }
}

struct Kernel { let file: String; let pipeline: MTLComputePipelineState; let fields: [Field]; let fn: MTLFunction }

func build(_ file: String) -> Kernel {
    let src = try! String(contentsOfFile: file, encoding: .utf8)
    let opts = MTLCompileOptions()
    opts.mathMode = .relaxed  // as the emulator compiles (MslMathMode.Default); mathmode=safe for the other
    if let mm = sets["mathmode"], mm == "safe" { opts.mathMode = .safe }
    if let mm = sets["mathmode"], mm == "fast" { opts.mathMode = .fast }
    if src.hasPrefix("// kbench:mathmode=fast") { opts.mathMode = .fast }
    let lib: MTLLibrary
    do { lib = try device.makeLibrary(source: src, options: opts) } catch { fail("\(file): \(error)") }
    let fcv = MTLFunctionConstantValues()
    for (k, v) in sets where k.hasPrefix("fc.") { var u = UInt32(v)!; fcv.setConstantValue(&u, type: .uint, index: Int(k.dropFirst(3))!) }
    let fn: MTLFunction
    do { fn = try lib.makeFunction(name: "gen5_cs", constantValues: fcv) } catch { fail("\(file): \(error)") }
    let desc = MTLComputePipelineDescriptor(); desc.computeFunction = fn
    let ps: MTLComputePipelineState
    do { ps = try device.makeComputePipelineState(descriptor: desc, options: [], reflection: nil) } catch { fail("\(file): \(error)") }
    return Kernel(file: file, pipeline: ps, fields: parseStruct(src), fn: fn)
}

func encode(_ k: Kernel, _ inp: Inputs, _ cb: MTLCommandBuffer, _ count: Int) {
    let enc = k.fn.makeArgumentEncoder(bufferIndex: 0)
    let ab = device.makeBuffer(length: max(enc.encodedLength, 16), options: .storageModeShared)!
    enc.setArgumentBuffer(ab, offset: 0)
    var used: [MTLResource] = []
    var samplerIndex = 0
    for f in k.fields {
        for e in 0..<f.count {
            let id = f.id + e
            if f.name == "flattened_table" { enc.setBuffer(inp.table, offset: 0, index: id); used.append(inp.table) }
            else if f.name == "flattened_table_words" { enc.constantData(at: id).storeBytes(of: UInt32(512), as: UInt32.self) }
            else if f.name == "step_report" { enc.setBuffer(inp.step, offset: 0, index: id); used.append(inp.step) }
            else if f.name == "buffer_bytes" { enc.constantData(at: id).storeBytes(of: inp.bufferBytes[e] ?? 0, as: UInt32.self) }
            else if f.type.contains("uint*") {
                let key = f.name.hasPrefix("buffers") ? "buf\(e)" : "buf" + f.name.replacingOccurrences(of: "buffer_", with: "")
                let b = inp.buffers[key]!; enc.setBuffer(b, offset: 0, index: id); used.append(b)
            } else if f.type.contains("sampler") { enc.setSamplerState(inp.samplers[samplerIndex], index: id); samplerIndex += 1 }
            else if let ts = inp.textures[f.name] { enc.setTexture(ts[e], index: id); used.append(ts[e]) }
            else { fail("unbound field \(f.name) \(f.type)") }
        }
    }
    let ce = cb.makeComputeCommandEncoder()!
    ce.setComputePipelineState(k.pipeline)
    ce.setBuffer(ab, offset: 0, index: 0)
    ce.setBuffer(inp.push, offset: 0, index: 1)
    ce.useResources(used, usage: [.read, .write])
    for _ in 0..<count { ce.dispatchThreadgroups(groups, threadsPerThreadgroup: tg) }
    ce.endEncoding()
}

let kernels = files.map(build)
// Verification: each kernel once on fresh identical inputs.
var refHash = ""
for (i, k) in kernels.enumerated() {
    let inp = Inputs(k.fields)
    let cb = queue.makeCommandBuffer()!
    encode(k, inp, cb, 1); cb.commit(); cb.waitUntilCompleted()
    if let e = cb.error { fail("\(k.file): \(e)") }
    let h = inp.outputHash()
    let steps = inp.step.contents().load(as: UInt32.self)
    if sets["probes"] != nil { let c = inp.step.contents().bindMemory(to: UInt32.self, capacity: 1024); print((1...Int(sets["probes"]!)!).map { "\($0):\(c[$0])" }.joined(separator: " ")) }
    if i == 0 { refHash = h }
    print(String(format: "verify %@ hash=%@ %@ stepcap=%u maxthreads=%d", (k.file as NSString).lastPathComponent, h, h == refHash ? "MATCH" : "DIFFERS", steps, k.pipeline.maxTotalThreadsPerThreadgroup))
}
// Timing: interleaved passes on one shared input set per kernel.
let inputs = kernels.map { Inputs($0.fields) }
var times = [[Double]](repeating: [], count: kernels.count)
for pass in 0..<(passes + 1) {
    let order = pass % 2 == 0 ? Array(kernels.indices) : Array(kernels.indices.reversed())
    for i in order {
        let cb = queue.makeCommandBuffer()!
        encode(kernels[i], inputs[i], cb, reps); cb.commit(); cb.waitUntilCompleted()
        if pass > 0 { times[i].append((cb.gpuEndTime - cb.gpuStartTime) * 1000.0 / Double(reps)) }
    }
}
for (i, k) in kernels.enumerated() {
    let s = times[i].sorted()
    print(String(format: "time %@ median=%.3f ms min=%.3f max=%.3f (per dispatch, %d groups)", (k.file as NSString).lastPathComponent, s[s.count / 2], s.first!, s.last!, groups.width * groups.height * groups.depth))
}
