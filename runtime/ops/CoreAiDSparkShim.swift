// DSpark backbone functions in the same CoreAI bridge dylib as the dense-FFN
// shim. Fixed-shape .aimodel functions bind caller-owned shared memory and
// report completion through the caller's MTLSharedEvent values.
import CoreAI
import Foundation
import Metal

public struct DSparkRawBuf { var buffer: UnsafeMutableRawPointer; var offset: UInt64 }
public struct DSparkRawJob {
  var embedded, rope_cos, rope_sin, context_mask, block_mask: DSparkRawBuf
  var context_keys, context_values, final_hidden: DSparkRawBuf
  var wait, signal: UInt64
}

private final class DSparkSlot {
  let model: AIModel
  let function: InferenceFunction
  let stream: ComputeStream
  let queue: any MTLCommandQueue
  let event: any MTLSharedEvent
  let lanes, rows, hidden, layers, kvHeads, headDim, ring: Int
  let jobs = DispatchSemaphore(value: 1)

  init(model: AIModel, function: InferenceFunction, queue: any MTLCommandQueue,
       event: any MTLSharedEvent, lanes: Int, rows: Int, hidden: Int, layers: Int,
       kvHeads: Int, headDim: Int, ring: Int) {
    self.model = model
    self.function = function
    self.queue = queue
    self.stream = ComputeStream(commandQueue: queue)
    self.event = event
    self.lanes = lanes
    self.rows = rows
    self.hidden = hidden
    self.layers = layers
    self.kvHeads = kvHeads
    self.headDim = headDim
    self.ring = ring
  }

  var embeddedBytes: Int { lanes * rows * hidden * 2 }
  var ropeBytes: Int { lanes * rows * (headDim / 2) * 2 }
  var contextMaskBytes: Int { lanes * ring * 2 }
  var blockMaskBytes: Int { lanes * rows * rows * 2 }
  var keyBytes: Int { layers * lanes * kvHeads * ring * headDim * 2 }
  var valueBytes: Int { keyBytes }
  var embeddedShape: [Int] { [lanes, rows, hidden] }
  var ropeShape: [Int] { [lanes, rows, headDim / 2] }
  var contextMaskShape: [Int] { [lanes, ring] }
  var blockMaskShape: [Int] { [lanes, 1, rows, rows] }
  var keyShape: [Int] { [layers, lanes, kvHeads, ring, headDim] }
  var valueShape: [Int] { [layers, lanes, kvHeads, headDim, ring] }
}

private var dsparkLastError: NSString?
private let dsparkTraceEnabled = ProcessInfo.processInfo.environment["RICHENGINE_DSPARK_TRACE"] != nil
private let dsparkTraceStart = ProcessInfo.processInfo.systemUptime

private func dsparkTrace(_ message: String) {
  guard dsparkTraceEnabled else { return }
  let now = ProcessInfo.processInfo.systemUptime - dsparkTraceStart
  FileHandle.standardError.write(String(format: "dspark-trace %.3f %@\n", now, message).data(using: .utf8)!)
}

private func dsparkFail(_ message: String,
                        _ error: UnsafeMutablePointer<UnsafePointer<CChar>?>?) -> UnsafeMutableRawPointer? {
  dsparkLastError = message as NSString
  error?.pointee = UnsafePointer(dsparkLastError!.utf8String)
  return nil
}

private func dsparkShape(_ f: InferenceFunction, _ name: String) -> [Int]? {
  guard let d = f.descriptor.inputDescriptor(of: name), case .ndArray(let nd) = d else { return nil }
  return nd.shape
}

private func dsparkScalar(_ f: InferenceFunction, _ name: String) -> NDArray.ScalarType? {
  guard let d = f.descriptor.inputDescriptor(of: name), case .ndArray(let nd) = d else { return nil }
  return nd.scalarType
}

private func dsparkBuffer(_ raw: UnsafeMutableRawPointer, _ offset: UInt64) -> (any MTLBuffer, Int) {
  (Unmanaged<AnyObject>.fromOpaque(raw).takeUnretainedValue() as! any MTLBuffer, Int(offset))
}

// CoreAI hazard-tracks bound buffers. An untracked alias over the same
// shared memory avoids deadlocking against the caller's open Metal command;
// the shared-event values remain the ordering contract.
private func dsparkUntracked(_ raw: UnsafeMutableRawPointer, _ offset: UInt64, _ bytes: Int,
                             keep: inout [AnyObject]) -> (any MTLBuffer, Int) {
  let source = Unmanaged<AnyObject>.fromOpaque(raw).takeUnretainedValue() as! any MTLBuffer
  let contents = source.contents()
  guard let alias = source.device.makeBuffer(bytesNoCopy: contents.advanced(by: Int(offset)),
                                             length: bytes,
                                             options: [.storageModeShared, .hazardTrackingModeUntracked],
                                             deallocator: nil) else {
    return (source, Int(offset))
  }
  keep.append(source)
  keep.append(alias)
  return (alias, 0)
}

private func dsparkInputs(_ slot: DSparkSlot, _ job: DSparkRawJob,
                          keep: inout [AnyObject]) -> [String: InferenceFunction.AsyncValue] {
  var inputs: [String: InferenceFunction.AsyncValue] = [:]
  let binds: [(String, DSparkRawBuf, [Int], Int)] = [
    ("embedded", job.embedded, slot.embeddedShape, slot.embeddedBytes),
    ("rope_cos", job.rope_cos, slot.ropeShape, slot.ropeBytes),
    ("rope_sin", job.rope_sin, slot.ropeShape, slot.ropeBytes),
    ("context_mask", job.context_mask, slot.contextMaskShape, slot.contextMaskBytes),
    ("block_mask", job.block_mask, slot.blockMaskShape, slot.blockMaskBytes),
    ("context_keys", job.context_keys, slot.keyShape, slot.keyBytes),
    ("context_values", job.context_values, slot.valueShape, slot.valueBytes),
  ]
  for (name, bound, shape, bytes) in binds {
    let (buffer, offset) = dsparkUntracked(bound.buffer, bound.offset, bytes, keep: &keep)
    inputs[name] = .init(unsafeBuffer: buffer, byteOffset: offset,
                         scalarType: .float16, shape: shape)
  }
  return inputs
}

private func warmDSpark(_ slot: DSparkSlot, on device: any MTLDevice) async throws {
  func buffer(_ bytes: Int) -> any MTLBuffer {
    device.makeBuffer(length: bytes, options: .storageModeShared)!
  }
  let inputs: [String: InferenceFunction.AsyncValue] = [
    "embedded": .init(unsafeBuffer: buffer(slot.embeddedBytes), scalarType: .float16, shape: slot.embeddedShape),
    "rope_cos": .init(unsafeBuffer: buffer(slot.ropeBytes), scalarType: .float16, shape: slot.ropeShape),
    "rope_sin": .init(unsafeBuffer: buffer(slot.ropeBytes), scalarType: .float16, shape: slot.ropeShape),
    "context_mask": .init(unsafeBuffer: buffer(slot.contextMaskBytes), scalarType: .float16, shape: slot.contextMaskShape),
    "block_mask": .init(unsafeBuffer: buffer(slot.blockMaskBytes), scalarType: .float16, shape: slot.blockMaskShape),
    "context_keys": .init(unsafeBuffer: buffer(slot.keyBytes), scalarType: .float16, shape: slot.keyShape),
    "context_values": .init(unsafeBuffer: buffer(slot.valueBytes), scalarType: .float16, shape: slot.valueShape),
  ]
  let result = try slot.function.encode(inputs: inputs, to: slot.stream)
  guard let output = result["final_hidden"] else {
    throw NSError(domain: "coreai-dspark", code: 1,
                  userInfo: [NSLocalizedDescriptionKey: "no final_hidden output"])
  }
  _ = try await output.ndArray
}

@_cdecl("coreai_dspark_open")
public func coreai_dspark_open(_ path: UnsafePointer<CChar>, _ name: UnsafePointer<CChar>,
                               _ device: UnsafeMutableRawPointer, _ event: UnsafeMutableRawPointer,
                               _ lanes: UInt64, _ rows: UInt64, _ hidden: UInt64,
                               _ layers: UInt64, _ kvHeads: UInt64, _ headDim: UInt64,
                               _ ring: UInt64,
                               _ error: UnsafeMutablePointer<UnsafePointer<CChar>?>?) -> UnsafeMutableRawPointer? {
  let device = Unmanaged<AnyObject>.fromOpaque(device).takeUnretainedValue() as! any MTLDevice
  let event = Unmanaged<AnyObject>.fromOpaque(event).takeUnretainedValue() as! any MTLSharedEvent
  let url = URL(fileURLWithPath: String(cString: path))
  let functionName = String(cString: name)
  let sem = DispatchSemaphore(value: 0)
  var result: UnsafeMutableRawPointer?
  var failure: String?
  Task {
    do {
      let computeUnit: ComputeUnitKind =
        ProcessInfo.processInfo.environment["RICHENGINE_COREAI_COMPUTE"] == "gpu"
          ? .gpu : .neuralEngine
      let model = try await AIModel(contentsOf: url,
                                    options: SpecializationOptions(preferredComputeUnitKind: computeUnit))
      guard let f = try model.loadFunction(named: functionName) else {
        failure = "the asset has no function \(functionName)"
        sem.signal()
        return
      }
      let l = Int(lanes), r = Int(rows), h = Int(hidden), nl = Int(layers)
      let kv = Int(kvHeads), d = Int(headDim), ringSlots = Int(ring)
      let expected: [(String, [Int])] = [
        ("embedded", [l, r, h]),
        ("rope_cos", [l, r, d / 2]),
        ("rope_sin", [l, r, d / 2]),
        ("context_mask", [l, ringSlots]),
        ("block_mask", [l, 1, r, r]),
        ("context_keys", [nl, l, kv, ringSlots, d]),
        ("context_values", [nl, l, kv, d, ringSlots]),
      ]
      for (input, shape) in expected {
        if dsparkShape(f, input) != shape || dsparkScalar(f, input) != .float16 {
          failure = "input \(input) is \(dsparkShape(f, input).map(String.init(describing:)) ?? "missing"), not \(shape) fp16"
          sem.signal()
          return
        }
      }
      guard let queue = device.makeCommandQueue() else {
        failure = "no command queue on the Metal device"
        sem.signal()
        return
      }
      let slot = DSparkSlot(model: model, function: f, queue: queue, event: event,
                            lanes: l, rows: r, hidden: h, layers: nl,
                            kvHeads: kv, headDim: d, ring: ringSlots)
      do {
        try await warmDSpark(slot, on: device)
      } catch {
        failure = "the function did not warm up: \(error)"
        sem.signal()
        return
      }
      result = Unmanaged.passRetained(slot).toOpaque()
    } catch {
      failure = "\(error)"
    }
    sem.signal()
  }
  sem.wait()
  if let result { return result }
  return dsparkFail(failure ?? "an unknown error", error)
}

@_cdecl("coreai_dspark_start")
public func coreai_dspark_start(_ ref: UnsafeMutableRawPointer?, _ job: UnsafeRawPointer?,
                                _ report: (@convention(c) (UnsafeMutableRawPointer?, Int32) -> Void)?,
                                _ ctx: UnsafeMutableRawPointer?) -> Int32 {
  guard let ref, let job, let report else { return 0 }
  let slot = Unmanaged<DSparkSlot>.fromOpaque(ref).takeUnretainedValue()
  let j = job.load(as: DSparkRawJob.self)
  let listener = MTLSharedEventListener(dispatchQueue: DispatchQueue.global())
  dsparkTrace("registered wait=\(j.wait) signal=\(j.signal) current=\(slot.event.signaledValue)")
  slot.event.notify(listener, atValue: j.wait) { _, _ in
    dsparkTrace("ready wait=\(j.wait) signal=\(j.signal)")
    Task {
      var ok = false
      slot.jobs.wait()
      dsparkTrace("start wait=\(j.wait) signal=\(j.signal)")
      do {
        var keep: [AnyObject] = [listener]
        let inputs = dsparkInputs(slot, j, keep: &keep)
        let (target, _) = dsparkUntracked(j.final_hidden.buffer, j.final_hidden.offset,
                                          slot.embeddedBytes, keep: &keep)
        var outputValue = InferenceFunction.AsyncMutableValue(unsafeBuffer: target,
                                                              scalarType: .float16,
                                                              shape: slot.embeddedShape)
        var outputViews = InferenceFunction.AsyncMutableViews()
        outputViews.insert(&outputValue, for: "final_hidden")
        _ = try slot.function.encode(inputs: inputs, outputViews: outputViews, to: slot.stream)
        dsparkTrace("encoded wait=\(j.wait) signal=\(j.signal)")
        guard let array = try await outputValue.ndArray, array.shape == slot.embeddedShape else {
          throw NSError(domain: "coreai-dspark", code: 2,
                        userInfo: [NSLocalizedDescriptionKey: "no final_hidden output materialized"])
        }
        dsparkTrace("materialized wait=\(j.wait) signal=\(j.signal)")
        ok = true
      } catch {
        FileHandle.standardError.write("coreai dspark job failed: \(error)\n".data(using: .utf8)!)
      }
      slot.event.signaledValue = j.signal
      dsparkTrace("signaled wait=\(j.wait) signal=\(j.signal)")
      slot.jobs.signal()
      report(ctx, ok ? 1 : 0)
      dsparkTrace("reported wait=\(j.wait) signal=\(j.signal)")
    }
  }
  return 1
}

@_cdecl("coreai_dspark_close")
public func coreai_dspark_close(_ ref: UnsafeMutableRawPointer?) {
  guard let ref else { return }
  Unmanaged<DSparkSlot>.fromOpaque(ref).release()
}
