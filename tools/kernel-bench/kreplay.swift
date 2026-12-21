// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
//
// kreplay: replays one in-game compute dispatch captured with SHARPEMU_DIAG_KERNEL_CAPTURE (MetalRenderHost.KernelCapture)
// on the device, with the captured inputs, and compares what it writes byte for byte with what the game's dispatch wrote.
// Usage:
//   kreplay <capture dir> [--reps N] [--passes P] [--generic] [--time] [--save <dir>] [variant.metal ...]
// Without variants it replays the capture's own kernel.metal (that validates the replay against the game). Every variant
// is run on fresh copies of the same inputs and compared with the capture and with the first kernel. --generic makes
// the functions without the dispatch's buffer-word constants (the generic pipeline: same result, other code).
// --time adds GPU timing: --passes interleaved passes of --reps dispatches each, median and min per dispatch.
import Foundation
import Metal

func fail(_ s: String) -> Never { FileHandle.standardError.write((s + "\n").data(using: .utf8)!); exit(2) }

var args = Array(CommandLine.arguments.dropFirst())
guard !args.isEmpty else { fail("usage: kreplay <capture dir> [--reps N] [--passes P] [--generic] [--time] [variant.metal ...]") }
let dir = URL(fileURLWithPath: args.removeFirst())
var reps = 3, passes = 7, generic = false, timing = false
var files: [String] = []
var saveDir: String? = nil
while !args.isEmpty {
    let a = args.removeFirst()
    switch a {
    case "--reps": reps = Int(args.removeFirst())!
    case "--passes": passes = Int(args.removeFirst())!
    case "--generic": generic = true
    case "--time": timing = true
    case "--save": saveDir = args.removeFirst()
    default: files.append(a)
    }
}
if files.isEmpty { files = [dir.appendingPathComponent("kernel.metal").path] }

let manifest = try! JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("manifest.json"))) as! [String: Any]
let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
func load(_ name: String) -> Data { try! Data(contentsOf: dir.appendingPathComponent(name)) }
func exists(_ name: String) -> Bool { FileManager.default.fileExists(atPath: dir.appendingPathComponent(name).path) }
func ints(_ v: Any?) -> [Int] { (v as! [Any]).map { ($0 as! NSNumber).intValue } }

let groups3 = ints(manifest["groups"]), threads3 = ints(manifest["threads"])
let groups = MTLSize(width: max(groups3[0], 1), height: max(groups3[1], 1), depth: max(groups3[2], 1))
let threads = MTLSize(width: threads3[0], height: threads3[1], depth: threads3[2])
let fields = manifest["fields"] as! [[String: Any]]
let bufferElements = manifest["buffers"] as! [[String: Any]]
let regions = manifest["regions"] as! [[String: Any]]
let textures = manifest["textures"] as! [[String: Any]]
let samplerDescs = manifest["samplers"] as! [[String: Any]]
let blobCount = (manifest["blobs"] as! NSNumber).intValue
var constants: [Int: UInt32] = [:]
for item in ((manifest["bufferWordConstants"] as? String) ?? "").split(separator: ",") {
    let kv = item.split(separator: "="); constants[Int(kv[0])!] = UInt32(kv[1])!
}

func blitWait(_ body: (MTLBlitCommandEncoder) -> Void) {
    let cb = queue.makeCommandBuffer()!, bl = cb.makeBlitCommandEncoder()!
    body(bl); bl.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    if let e = cb.error { fail("blit: \(e)") }
}

typealias Part = (slice: Int, level: Int, offset: Int, rowBytes: Int, imageBytes: Int, w: Int, h: Int, d: Int, plane: Int)
func parts(_ t: [String: Any]) -> [Part] {
    (t["parts"] as! [[Any]]).map { p in let v = p.map { ($0 as! NSNumber).intValue }; return (v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v.count > 8 ? v[8] : 0) }
}

let samplers: [MTLSamplerState] = samplerDescs.map { s in
    let d = MTLSamplerDescriptor()
    func n(_ k: String) -> UInt { (s[k] as! NSNumber).uintValue }
    d.minFilter = MTLSamplerMinMagFilter(rawValue: n("minFilter"))!
    d.magFilter = MTLSamplerMinMagFilter(rawValue: n("magFilter"))!
    d.mipFilter = MTLSamplerMipFilter(rawValue: n("mipFilter"))!
    d.sAddressMode = MTLSamplerAddressMode(rawValue: n("sAddressMode"))!
    d.tAddressMode = MTLSamplerAddressMode(rawValue: n("tAddressMode"))!
    d.rAddressMode = MTLSamplerAddressMode(rawValue: n("rAddressMode"))!
    d.maxAnisotropy = Int(n("maxAnisotropy"))
    d.compareFunction = MTLCompareFunction(rawValue: n("compareFunction"))!
    d.borderColor = MTLSamplerBorderColor(rawValue: n("borderColor"))!
    d.normalizedCoordinates = (s["normalizedCoordinates"] as! Bool)
    d.lodMinClamp = (s["lodMinClamp"] as! NSNumber).floatValue
    d.lodMaxClamp = (s["lodMaxClamp"] as! NSNumber).floatValue
    d.supportArgumentBuffers = true
    return device.makeSamplerState(descriptor: d)!
}

// The captured inputs, read once; every run gets fresh device copies.
let regionIn = regions.map { load(($0["file"] as! String) + ".in") }
let textureIn = textures.map { load(($0["file"] as! String) + ".in") }
let blobIn = (0..<blobCount).map { load("b\($0).bin") }
let argumentBytes = load("arguments.bin")
let pushBytes = (manifest["hasPush"] as! Bool) ? load("push.bin") : Data()
let expectedRegions: [Data] = regions.map { r in let f = r["file"] as! String; return exists(f + ".out") ? load(f + ".out") : load(f + ".in") }
let expectedTextures: [Data] = textures.map { t in let f = t["file"] as! String; return exists(f + ".out") ? load(f + ".out") : load(f + ".in") }

final class Instance {
    var regionBuffers: [MTLBuffer] = []
    var textures: [MTLTexture] = []
    var blobs: [MTLBuffer] = []
    var arguments: MTLBuffer
    var push: MTLBuffer?
    var used: [MTLResource] = []
    var views: [MTLTexture] = []
    let zeroWord = device.makeBuffer(length: 16, options: .storageModeShared)!
    let counters = device.makeBuffer(length: 4096 * 4, options: .storageModeShared)!
    init() {
        memset(zeroWord.contents(), 0, 16); memset(counters.contents(), 0, 4096 * 4)
        for d in regionIn {
            let b = device.makeBuffer(length: max(d.count, 16), options: .storageModeShared)!
            _ = d.withUnsafeBytes { memcpy(b.contents(), $0.baseAddress!, d.count) }
            regionBuffers.append(b); used.append(b)
        }
        for b in blobIn {
            let m = device.makeBuffer(length: max(b.count, 16), options: .storageModeShared)!
            _ = b.withUnsafeBytes { memcpy(m.contents(), $0.baseAddress!, b.count) }
            blobs.append(m); used.append(m)
        }
        for (i, t) in kreplayTextures.enumerated() {
            func n(_ k: String) -> Int { (t[k] as! NSNumber).intValue }
            let d = MTLTextureDescriptor()
            d.textureType = MTLTextureType(rawValue: UInt(n("type")))!
            d.pixelFormat = MTLPixelFormat(rawValue: UInt(n("format")))!
            d.width = n("width"); d.height = n("height"); d.depth = n("depth"); d.arrayLength = n("arrayLength")
            d.mipmapLevelCount = n("levels")
            d.usage = MTLTextureUsage(rawValue: UInt(n("usage"))).union([.shaderRead, .pixelFormatView])
            d.storageMode = .private
            let tex = device.makeTexture(descriptor: d)!
            let data = textureIn[i]
            let staging = device.makeBuffer(length: max(data.count, 16), options: .storageModeShared)!
            _ = data.withUnsafeBytes { memcpy(staging.contents(), $0.baseAddress!, data.count) }
            blitWait { bl in
                for p in parts(t) {
                    bl.copy(from: staging, sourceOffset: p.offset, sourceBytesPerRow: p.rowBytes, sourceBytesPerImage: p.imageBytes,
                            sourceSize: MTLSize(width: p.w, height: p.h, depth: p.d), to: tex, destinationSlice: p.slice,
                            destinationLevel: p.level, destinationOrigin: MTLOrigin(), options: MTLBlitOption(rawValue: UInt(p.plane)))
                }
            }
            textures.append(tex); used.append(tex)
        }
        arguments = device.makeBuffer(length: max(argumentBytes.count, 16), options: .storageModeShared)!
        _ = argumentBytes.withUnsafeBytes { memcpy(arguments.contents(), $0.baseAddress!, argumentBytes.count) }
        let raw = arguments.contents()
        var addressRanges = 0
        func put(_ offset: Int, _ value: UInt64) { raw.storeBytes(of: value, toByteOffset: offset, as: UInt64.self) }
        for f in fields {
            let offset = (f["offset"] as! NSNumber).intValue
            for (e, element) in (f["elements"] as! [Any]).enumerated() {
                guard let el = element as? [String: Any] else { continue }
                let at = offset + e * 8
                if let b = el["buffer"] as? NSNumber {
                    let be = bufferElements[b.intValue]
                    put(at, regionBuffers[(be["region"] as! NSNumber).intValue].gpuAddress + (be["offset"] as! NSNumber).uint64Value)
                } else if let t = el["texture"] as? NSNumber, let v = el["view"] as? [NSNumber] {
                    // [format, type, first level, levels, first slice, slices] of the captured root
                    let x = v.map { $0.intValue }
                    // the seventh value, when present, is MTLTextureSwizzleChannels packed red..alpha from the low byte
                    let z = x.count > 6 ? UInt32(x[6]) : 0x05040302
                    func ch(_ k: UInt32) -> MTLTextureSwizzle { MTLTextureSwizzle(rawValue: UInt8((z >> (8 * k)) & 0xFF))! }
                    let view = textures[t.intValue].makeTextureView(pixelFormat: MTLPixelFormat(rawValue: UInt(x[0]))!,
                        textureType: MTLTextureType(rawValue: UInt(x[1]))!, levels: x[2]..<(x[2] + x[3]), slices: x[4]..<(x[4] + x[5]),
                        swizzle: MTLTextureSwizzleChannels(red: ch(0), green: ch(1), blue: ch(2), alpha: ch(3)))!
                    views.append(view)
                    put(at, view.gpuResourceID._impl)
                } else if let t = el["texture"] as? NSNumber {
                    put(at, textures[t.intValue].gpuResourceID._impl)
                } else if let s = el["sampler"] as? NSNumber {
                    put(at, samplers[s.intValue].gpuResourceID._impl)
                } else if let b = el["blob"] as? NSNumber {
                    put(at, blobs[b.intValue].gpuAddress)
                } else if let table = el["addressTable"] as? [[String: Any]] {
                    // Gen5AddressRange { first_page, page_count, base }, sorted, without the granule index.
                    let t = device.makeBuffer(length: max(table.count * 24, 24), options: .storageModeShared)!
                    for (k, entry) in table.enumerated() {
                        let be = bufferElements[(entry["buffer"] as! NSNumber).intValue]
                        let base = regionBuffers[(be["region"] as! NSNumber).intValue].gpuAddress + (be["offset"] as! NSNumber).uint64Value
                        t.contents().storeBytes(of: (entry["firstPage"] as! NSNumber).uint64Value, toByteOffset: k * 24, as: UInt64.self)
                        t.contents().storeBytes(of: (entry["pageCount"] as! NSNumber).uint64Value, toByteOffset: k * 24 + 8, as: UInt64.self)
                        t.contents().storeBytes(of: base, toByteOffset: k * 24 + 16, as: UInt64.self)
                    }
                    blobs.append(t); used.append(t)
                    put(at, t.gpuAddress)
                    addressRanges = table.count
                } else { fail("unknown element \(el)") }
            }
        }
        for f in fields where (f["kind"] as! String) == "DeviceAddressPageTable" && (f["fieldKind"] as! String) == "Word" {
            raw.storeBytes(of: UInt32(addressRanges), toByteOffset: (f["offset"] as! NSNumber).intValue, as: UInt32.self)
        }
        if !pushBytes.isEmpty {
            let p = device.makeBuffer(length: max(pushBytes.count, 16), options: .storageModeShared)!
            _ = pushBytes.withUnsafeBytes { memcpy(p.contents(), $0.baseAddress!, pushBytes.count) }
            push = p
        }
    }
    func encode(_ cb: MTLCommandBuffer, _ pipeline: MTLComputePipelineState, _ count: Int) {
        let ce = cb.makeComputeCommandEncoder()!
        ce.setComputePipelineState(pipeline)
        ce.setBuffer(arguments, offset: 0, index: 0)
        if let p = push { ce.setBuffer(p, offset: 0, index: 1) }
        // ablate.py variants: a runtime zero word (index 2) and per-site counters (index 3); others ignore them.
        ce.setBuffer(zeroWord, offset: 0, index: 2)
        ce.setBuffer(counters, offset: 0, index: 3)
        ce.useResources(used + views, usage: [.read, .write])
        for _ in 0..<count { ce.dispatchThreadgroups(groups, threadsPerThreadgroup: threads) }
        ce.endEncoding()
    }
    func readTexture(_ i: Int) -> Data {
        let t = kreplayTextures[i], tex = textures[i]
        let total = expectedTextures[i].count
        let staging = device.makeBuffer(length: max(total, 16), options: .storageModeShared)!
        blitWait { bl in
            for p in parts(t) {
                bl.copy(from: tex, sourceSlice: p.slice, sourceLevel: p.level, sourceOrigin: MTLOrigin(),
                        sourceSize: MTLSize(width: p.w, height: p.h, depth: p.d), to: staging, destinationOffset: p.offset,
                        destinationBytesPerRow: p.rowBytes, destinationBytesPerImage: p.imageBytes, options: MTLBlitOption(rawValue: UInt(p.plane)))
            }
        }
        return Data(bytes: staging.contents(), count: total)
    }
    func outputs() -> [Data] {
        regionBuffers.enumerated().map { Data(bytes: $0.element.contents(), count: regionIn[$0.offset].count) } +
            textures.indices.map { readTexture($0) }
    }
}
let kreplayTextures = textures

func build(_ file: String) -> MTLComputePipelineState {
    let src = try! String(contentsOfFile: file, encoding: .utf8)
    // As the emulator compiles translated MSL (MetalNative.ApplyMslCompileOptions): relaxed math with precise library
    // functions, invariance preserved, MSL 3.2.
    let opts = MTLCompileOptions(); opts.mathMode = .relaxed; opts.mathFloatingPointFunctions = .precise
    opts.preserveInvariance = true; opts.languageVersion = .version3_2
    let lib: MTLLibrary
    do { lib = try device.makeLibrary(source: src, options: opts) } catch { fail("\(file): \(error)") }
    let base = lib.makeFunction(name: "gen5_cs")!
    let fcv = MTLFunctionConstantValues()
    for (name, c) in base.functionConstantsDictionary {
        if c.type == .bool { var f = false; fcv.setConstantValue(&f, type: .bool, index: c.index) }
        else if c.type == .uint, !generic, var v = constants[c.index] { fcv.setConstantValue(&v, type: .uint, index: c.index) }
        else if c.required { fail("\(file): required function constant \(name) has no value") }
    }
    let fn: MTLFunction
    do { fn = try lib.makeFunction(name: "gen5_cs", constantValues: fcv) } catch { fail("\(file): \(error)") }
    do { return try device.makeComputePipelineState(function: fn) } catch { fail("\(file): \(error)") }
}

func names() -> [String] { regions.map { $0["file"] as! String } + textures.map { $0["file"] as! String } }
// Bytes that differ and the first one; a texture's offset is in its packed slice/level layout.
func compare(_ a: [Data], _ b: [Data]) -> (Bool, String) {
    var same = true, report: [String] = []
    for (i, n) in names().enumerated() {
        if a[i] == b[i] { continue }
        same = false
        var diff = 0, first = -1
        a[i].withUnsafeBytes { x in b[i].withUnsafeBytes { y in
            let px = x.bindMemory(to: UInt8.self), py = y.bindMemory(to: UInt8.self)
            for k in 0..<min(px.count, py.count) where px[k] != py[k] { diff += 1; if first < 0 { first = k } }
        } }
        report.append("\(n): \(diff) bytes differ, first at \(first)")
    }
    return (same, report.joined(separator: "; "))
}

let expected = expectedRegions + expectedTextures
let written = names().enumerated().filter { expected[$0.offset] != (($0.offset < regions.count) ? regionIn[$0.offset] : textureIn[$0.offset - regions.count]) }.map { $0.element }
print("capture \(dir.lastPathComponent): groups \(groups.width)x\(groups.height)x\(groups.depth) threads \(threads.width)x\(threads.height)x\(threads.depth), \(regions.count) regions, \(textures.count) textures, \(samplers.count) samplers; written by the game: \(written.joined(separator: " "))")
let pipelines = files.map(build)
var reference: [Data]? = nil
var countersOfFirstRun: MTLBuffer = device.makeBuffer(length: 16)!
for (i, p) in pipelines.enumerated() {
    var runs: [[Data]] = []
    for _ in 0..<(i == 0 ? 2 : 1) {
        let inst = Instance()
        let cb = queue.makeCommandBuffer()!
        inst.encode(cb, p, 1); cb.commit(); cb.waitUntilCompleted()
        if let e = cb.error { fail("\(files[i]): \(e)") }
        runs.append(inst.outputs())
        if runs.count == 1 { countersOfFirstRun = inst.counters }
    }
    let out = runs[0]
    if let src = try? String(contentsOfFile: files[i], encoding: .utf8), src.contains("sharpemu_abl_count[") {
        // The counting variant: one line per site with a non-zero count (the first verification run's).
        let c = countersOfFirstRun.contents().bindMemory(to: UInt32.self, capacity: 4096)
        var lines: [String] = []
        for k in 0..<4096 where c[k] != 0 { lines.append("\(k)\t\(c[k])") }
        let path = (files[i] as NSString).deletingPathExtension + ".counts.tsv"
        try! lines.joined(separator: "\n").write(toFile: path, atomically: true, encoding: .utf8)
        print("counts -> \(path)")
    }
    let (vsCapture, why) = compare(out, expected)
    var line = "verify \((files[i] as NSString).lastPathComponent): capture \(vsCapture ? "MATCH" : "DIFFERS (\(why))")"
    if i == 0 { let (det, dwhy) = compare(runs[0], runs[1]); line += det ? ", deterministic" : ", NOT deterministic (\(dwhy))"; reference = out }
    else { let (vsRef, rwhy) = compare(out, reference!); line += vsRef ? ", first kernel MATCH" : ", first kernel DIFFERS (\(rwhy))" }
    print(line)
    if let s = saveDir {
        try? FileManager.default.createDirectory(atPath: s, withIntermediateDirectories: true)
        for (k, n) in names().enumerated() { try! out[k].write(to: URL(fileURLWithPath: "\(s)/\(i).\(n).bin")) }
    }
}
if timing {
    let instances = pipelines.map { _ in Instance() }
    var times = [[Double]](repeating: [], count: pipelines.count)
    for pass in 0..<(passes + 1) {
        let order = pass % 2 == 0 ? Array(pipelines.indices) : Array(pipelines.indices.reversed())
        for i in order {
            let cb = queue.makeCommandBuffer()!
            instances[i].encode(cb, pipelines[i], reps); cb.commit(); cb.waitUntilCompleted()
            if pass > 0 { times[i].append((cb.gpuEndTime - cb.gpuStartTime) * 1000.0 / Double(reps)) }
        }
    }
    for (i, f) in files.enumerated() {
        let s = times[i].sorted()
        print(String(format: "time %@ median=%.3f ms min=%.3f max=%.3f", (f as NSString).lastPathComponent, s[s.count / 2], s.first!, s.last!))
    }
}
