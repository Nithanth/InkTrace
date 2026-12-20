// inktrace-capture · display or window frame + input-event capture helper.
//
// Protocol (JSONL on stdout):
//   list mode:    {"displays":[...], "windows":[{i,app,title,x,y,w,h}, ...]}
//   capture mode: {"type":"start",...} then frame/event lines, then {"type":"end",...}
// stdin: "stop\n" or EOF ends capture (also Ctrl+Opt+Cmd+S). All timestamps are seconds of system uptime.
import Foundation
import AppKit
import ApplicationServices
import ScreenCaptureKit

let startUptime = ProcessInfo.processInfo.systemUptime
func now() -> Double { ProcessInfo.processInfo.systemUptime - startUptime }

func emit(_ object: [String: Any]) {
    guard var data = try? JSONSerialization.data(withJSONObject: object) else { return }
    data.append(10)
    FileHandle.standardOutput.write(data)
    fflush(stdout)
}

func fail(_ message: String) -> Never {
    emit(["type": "error", "message": message])
    exit(1)
}

func compositeFrame(_ w: SCWindow, in allWindows: [SCWindow]) -> CGRect {
    // Some apps (notably Chrome) render their tab bar and toolbar as separate
    // onscreen child windows stacked directly above the main SCWindow.frame, and
    // SCContentFilter(desktopIndependentWindow:) composites them into the frame.
    guard let pid = w.owningApplication?.processID else { return w.frame }
    let siblings = allWindows.filter {
        $0.windowID != w.windowID &&
        $0.owningApplication?.processID == pid &&
        $0.windowLayer == 0 &&
        $0.isOnScreen &&
        ($0.title ?? "").trimmingCharacters(in: .whitespaces).isEmpty &&
        abs($0.frame.origin.x - w.frame.origin.x) < 2 &&
        abs($0.frame.width - w.frame.width) < 2 &&
        $0.frame.maxY <= w.frame.minY + 2 &&
        $0.frame.minY >= w.frame.minY - 160
    }.sorted { $0.frame.maxY > $1.frame.maxY }
    var rect = w.frame
    for s in siblings where s.frame.maxY >= rect.minY - 2 {
        rect = rect.union(s.frame)
    }
    return rect
}

func displayInfo(_ d: SCDisplay, _ i: Int) -> [String: Any] {
    ["i": i,
     "kind": "display",
     "id": Int(d.displayID),
     "app": "Display \(i + 1)",
     "title": "\(d.width)×\(d.height) · entire screen (all apps & Spaces)",
     "x": d.frame.origin.x, "y": d.frame.origin.y,
     "w": d.frame.width, "h": d.frame.height]
}

func windowInfo(_ w: SCWindow, _ i: Int, frame: CGRect? = nil) -> [String: Any] {
    let f = frame ?? w.frame
    return ["i": i,
            "kind": "window",
            "id": Int(w.windowID),
            "app": w.owningApplication?.applicationName ?? "App",
            "title": w.title ?? "Untitled",
            "x": f.origin.x, "y": f.origin.y,
            "w": f.width, "h": f.height]
}

func shareableContent() -> SCShareableContent? {
    var result: SCShareableContent?
    let sem = DispatchSemaphore(value: 0)
    Task {
        result = try? await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
        sem.signal()
    }
    sem.wait()
    return result
}

func listTargets() -> ([SCDisplay], [SCWindow], [SCWindow]) {
    guard let space = shareableContent() else {
        fail("Could not read displays/windows. Grant Screen Recording to your terminal, then reopen it.")
    }
    let selectable = space.windows.filter {
        $0.windowLayer == 0 && $0.owningApplication != nil &&
        // offscreen windows report empty titles and are unidentifiable in the picker anyway
        !($0.title ?? "").trimmingCharacters(in: .whitespaces).isEmpty &&
        $0.frame.width >= 180 && $0.frame.height >= 120
    }.sorted {
        let a = $0.owningApplication?.applicationName ?? ""
        let b = $1.owningApplication?.applicationName ?? ""
        return a == b ? ($0.title ?? "") < ($1.title ?? "") : a < b
    }
    return (space.displays, selectable, space.windows)
}

func flags(_ f: CGEventFlags) -> [String] {
    var out: [String] = []
    if f.contains(.maskShift) { out.append("shift") }
    if f.contains(.maskControl) { out.append("ctrl") }
    if f.contains(.maskAlternate) { out.append("opt") }
    if f.contains(.maskCommand) { out.append("cmd") }
    return out
}

let axSystem: AXUIElement = {
    let sys = AXUIElementCreateSystemWide()
    AXUIElementSetMessagingTimeout(sys, 0.05)
    return sys
}()

func axString(_ el: AXUIElement, _ attr: String) -> String? {
    var raw: CFTypeRef?
    guard AXUIElementCopyAttributeValue(el, attr as CFString, &raw) == .success,
          let s = raw as? String else { return nil }
    let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { return nil }
    return String(trimmed.prefix(64))
}

func axElementAt(_ p: CGPoint) -> [String: Any]? {
    var elem: AXUIElement?
    guard AXUIElementCopyElementAtPosition(axSystem, Float(p.x), Float(p.y), &elem) == .success,
          let el = elem else { return nil }
    AXUIElementSetMessagingTimeout(el, 0.05)
    var out: [String: Any] = [:]
    let role = axString(el, kAXRoleAttribute)
    if let role { out["role"] = role }
    if let sub = axString(el, kAXSubroleAttribute) { out["subrole"] = sub }
    if role != "AXSecureTextField" {
        // Never read kAXValueAttribute — avoids capturing typed text or PII.
        let label = axString(el, kAXTitleAttribute)
            ?? axString(el, kAXDescriptionAttribute)
            ?? axString(el, kAXPlaceholderValueAttribute)
        if let label { out["title"] = label }
    }
    var posRef: CFTypeRef?, sizeRef: CFTypeRef?
    if AXUIElementCopyAttributeValue(el, kAXPositionAttribute as CFString, &posRef) == .success,
       AXUIElementCopyAttributeValue(el, kAXSizeAttribute as CFString, &sizeRef) == .success,
       let posVal = posRef, let sizeVal = sizeRef,
       CFGetTypeID(posVal) == AXValueGetTypeID(),
       CFGetTypeID(sizeVal) == AXValueGetTypeID() {
        var pt = CGPoint.zero
        var sz = CGSize.zero
        if AXValueGetValue(posVal as! AXValue, .cgPoint, &pt),
           AXValueGetValue(sizeVal as! AXValue, .cgSize, &sz),
           sz.width > 0, sz.height > 0, sz.width <= 4000, sz.height <= 4000 {
            out["bbox"] = [
                (pt.x * 10).rounded() / 10, (pt.y * 10).rounded() / 10,
                (sz.width * 10).rounded() / 10, (sz.height * 10).rounded() / 10,
            ]
        }
    }
    return out.isEmpty ? nil : out
}

// MARK: - capture session

final class Session: @unchecked Sendable {
    // All mutable state is touched only on the main thread (timer, runloop, main-queue hops).
    let filter: SCContentFilter
    let config: SCStreamConfiguration
    let fps: Double
    var frameSeq = 0
    var eventSeq = 0
    var captureInFlight = false
    var consecutiveErrors = 0
    var stopped = false

    init(filter: SCContentFilter, frame: CGRect, fps: Double, singleWindow: Bool) {
        self.filter = filter
        config = SCStreamConfiguration()
        config.showsCursor = true
        config.scalesToFit = true
        if singleWindow, #available(macOS 14.0, *) {
            config.ignoreShadowsSingleWindow = true
        }
        let edge = max(frame.width, frame.height)
        let scale = Double(max(filter.pointPixelScale, 1))
        let factor = min(scale, 1600.0 / max(edge, 1))
        config.width = max(1, Int(round(frame.width * factor)))
        config.height = max(1, Int(round(frame.height * factor)))
        self.fps = fps
    }

    convenience init(window: SCWindow, frame: CGRect, fps: Double) {
        self.init(filter: SCContentFilter(desktopIndependentWindow: window), frame: frame, fps: fps, singleWindow: true)
    }

    convenience init(display: SCDisplay, fps: Double) {
        self.init(filter: SCContentFilter(display: display, excludingWindows: []), frame: display.frame, fps: fps, singleWindow: false)
    }

    func tick() {
        guard !stopped, !captureInFlight else { return }
        captureInFlight = true
        let filter = self.filter, config = self.config
        Task {
            var captureError: Error?
            var image: CGImage?
            do {
                image = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config)
            } catch {
                captureError = error
            }
            DispatchQueue.main.async {
                self.captureInFlight = false
                guard !self.stopped else { return }
                guard let image,
                      let bytes = NSBitmapImageRep(cgImage: image).representation(
                          using: .jpeg, properties: [.compressionFactor: 0.8]) else {
                    self.consecutiveErrors += 1
                    if self.consecutiveErrors >= 6 {
                        let detail = captureError.map { " (\($0.localizedDescription))" } ?? ""
                        self.finish(error: "Window capture failed repeatedly\(detail)")
                    }
                    return
                }
                self.consecutiveErrors = 0
                self.frameSeq += 1
                emit(["type": "frame", "seq": self.frameSeq, "t": now(),
                      "w": image.width, "h": image.height,
                      "jpeg": bytes.base64EncodedString()])
            }
        }
    }

    func event(_ kind: String, _ extra: [String: Any]) {
        guard !stopped else { return }
        eventSeq += 1
        var body: [String: Any] = ["type": "event", "seq": eventSeq, "t": now(), "kind": kind]
        if let app = NSWorkspace.shared.frontmostApplication?.localizedName, !app.isEmpty {
            body["app"] = app
        }
        for (k, v) in extra { body[k] = v }
        emit(body)
    }

    func finish(error: String? = nil) {
        guard !stopped else { return }
        stopped = true
        if let error { emit(["type": "error", "message": error]) }
        emit(["type": "end", "t": now()])
        exit(0)
    }
}

var session: Session!
var eventTap: CFMachPort?

func tapCallback(proxy: CGEventTapProxy, type: CGEventType, event: CGEvent, refcon: UnsafeMutableRawPointer?) -> Unmanaged<CGEvent>? {
    if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
        if let tap = eventTap { CGEvent.tapEnable(tap: tap, enable: true) }
        return Unmanaged.passUnretained(event)
    }
    guard let session else { return Unmanaged.passUnretained(event) }
    let p = event.location
    switch type {
    case .leftMouseDown:
        var extra: [String: Any] = ["x": p.x, "y": p.y, "button": "left"]
        if let ax = axElementAt(p) { extra["ax"] = ax }
        session.event("mouse_down", extra)
        session.tick()
    case .leftMouseUp:
        session.event("mouse_up", ["x": p.x, "y": p.y, "button": "left"])
        session.tick()
    case .rightMouseDown:
        var extra: [String: Any] = ["x": p.x, "y": p.y, "button": "right"]
        if let ax = axElementAt(p) { extra["ax"] = ax }
        session.event("mouse_down", extra)
        session.tick()
    case .rightMouseUp:
        session.event("mouse_up", ["x": p.x, "y": p.y, "button": "right"])
    case .scrollWheel:
        session.event("scroll", ["x": p.x, "y": p.y,
                                 "dx": event.getDoubleValueField(.scrollWheelEventDeltaAxis2),
                                 "dy": event.getDoubleValueField(.scrollWheelEventDeltaAxis1)])
    case .keyDown:
        let keycode = event.getIntegerValueField(.keyboardEventKeycode)
        // Global stop hotkey: Ctrl+Opt+Cmd+S (keycode 1) stops cleanly without recording the key
        if keycode == 1,
           event.flags.contains(.maskControl),
           event.flags.contains(.maskAlternate),
           event.flags.contains(.maskCommand) {
            session.finish()
            return Unmanaged.passUnretained(event)
        }
        var chars = [UniChar](repeating: 0, count: 8)
        var len = 0
        event.keyboardGetUnicodeString(maxStringLength: 8, actualStringLength: &len, unicodeString: &chars)
        let text = len > 0 ? String(utf16CodeUnits: chars, count: len) : ""
        session.event("key_down", ["keycode": keycode,
                                   "chars": text, "flags": flags(event.flags)])
    case .flagsChanged:
        session.event("flags", ["keycode": event.getIntegerValueField(.keyboardEventKeycode),
                                "flags": flags(event.flags)])
    default:
        break
    }
    return Unmanaged.passUnretained(event)
}

func preflight(screen: Bool, accessibility: Bool) {
    if screen, !CGPreflightScreenCaptureAccess() {
        _ = CGRequestScreenCaptureAccess()
        guard CGPreflightScreenCaptureAccess() else {
            fail("Screen Recording permission missing. Grant it to your terminal in System Settings → Privacy & Security, reopen the terminal, retry.")
        }
    }
    if accessibility {
        guard AXIsProcessTrusted() else {
            fail("Accessibility permission missing. Grant it to your terminal in System Settings → Privacy & Security, reopen the terminal, retry.")
        }
    }
}

func captureMain(kind: String, selector: Int, byId: Bool, fps: Double) {
    preflight(screen: true, accessibility: true)
    let (displays, windows, allWindows) = listTargets()
    let targetInfo: [String: Any]
    if kind == "display" {
        let match: (offset: Int, element: SCDisplay)?
        if byId {
            match = displays.enumerated().first { Int($0.element.displayID) == selector }
        } else {
            match = displays.indices.contains(selector) ? (selector, displays[selector]) : nil
        }
        guard let (idx, display) = match else { fail("Display not found.") }
        session = Session(display: display, fps: fps)
        targetInfo = displayInfo(display, idx)
    } else {
        let match: (offset: Int, element: SCWindow)?
        if byId {
            match = windows.enumerated().first { Int($0.element.windowID) == selector }
        } else {
            match = windows.indices.contains(selector) ? (selector, windows[selector]) : nil
        }
        guard let (idx, window) = match else { fail("Window no longer available.") }
        let frame = compositeFrame(window, in: allWindows)
        session = Session(window: window, frame: frame, fps: fps)
        targetInfo = windowInfo(window, idx, frame: frame)
    }
    emit(["type": "start", "t": 0.0, "fps": fps, "window": targetInfo])

    var mask = 0 as CGEventMask
    for type: CGEventType in [.leftMouseDown, .leftMouseUp, .rightMouseDown, .rightMouseUp,
                              .scrollWheel, .keyDown, .flagsChanged] {
        mask |= 1 << type.rawValue
    }
    guard let tap = CGEvent.tapCreate(tap: .cghidEventTap, place: .headInsertEventTap,
                                      options: .listenOnly, eventsOfInterest: mask,
                                      callback: tapCallback, userInfo: nil) else {
        fail("Could not start input monitoring. Grant Accessibility to your terminal, reopen it, retry.")
    }
    eventTap = tap
    let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
    CFRunLoopAddSource(RunLoop.main.getCFRunLoop(), source, .commonModes)
    CGEvent.tapEnable(tap: tap, enable: true)

    FileHandle.standardInput.readabilityHandler = { handle in
        let data = handle.availableData
        if data.isEmpty || String(data: data, encoding: .utf8)?.contains("stop") == true {
            handle.readabilityHandler = nil
            DispatchQueue.main.async { session.finish() }
        }
    }

    Timer.scheduledTimer(withTimeInterval: 1.0 / fps, repeats: true) { _ in session.tick() }
    session.tick()
    RunLoop.main.run()
}

// MARK: - entry

// Initialize the AppKit/window-server connection before any CGEvent or
// ScreenCaptureKit calls — CLI binaries that jump straight into those APIs
// can otherwise abort with CGS_REQUIRE_INIT (did_initialize) assertions.
_ = NSApplication.shared

let args = CommandLine.arguments
if args.count >= 2, args[1] == "list" {
    preflight(screen: true, accessibility: false)
    let (displays, windows, allWindows) = listTargets()
    emit([
        "displays": displays.enumerated().map { displayInfo($1, $0) },
        "windows": windows.enumerated().map {
            windowInfo($1, $0, frame: compositeFrame($1, in: allWindows))
        },
    ])
} else if args.count >= 4, args[1] == "capture", args[2] == "display-id", let targetId = Int(args[3]) {
    let fps = args.count >= 5 ? min(4.0, max(0.5, Double(args[4]) ?? 2.0)) : 2.0
    captureMain(kind: "display", selector: targetId, byId: true, fps: fps)
} else if args.count >= 4, args[1] == "capture", args[2] == "window-id", let targetId = Int(args[3]) {
    let fps = args.count >= 5 ? min(4.0, max(0.5, Double(args[4]) ?? 2.0)) : 2.0
    captureMain(kind: "window", selector: targetId, byId: true, fps: fps)
} else if args.count >= 4, args[1] == "capture", args[2] == "display", let index = Int(args[3]) {
    let fps = args.count >= 5 ? min(4.0, max(0.5, Double(args[4]) ?? 2.0)) : 2.0
    captureMain(kind: "display", selector: index, byId: false, fps: fps)
} else if args.count >= 3, args[1] == "capture", let index = Int(args[2]) {
    let fps = args.count >= 4 ? min(4.0, max(0.5, Double(args[3]) ?? 2.0)) : 2.0
    captureMain(kind: "window", selector: index, byId: false, fps: fps)
} else {
    emit(["type": "error", "message": "usage: inktrace-capture list | capture [display|display-id|window-id] <index-or-id> [fps]"])
    exit(2)
}
