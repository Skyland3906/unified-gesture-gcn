import Cocoa
import Foundation

// Native click-through macOS AppKit laser pointer overlay for full-screen Keynote / PowerPoint / multi-screen talks.

final class LaserState {
    var wsUrl: String = "ws://127.0.0.1:8000/ws/pointer"
    var hand: String = "Right"
    var colorHex: String = "#ff3b30"
    var coreRadius: CGFloat = 7.0
    var trailMax: Int = 8
    var follow: CGFloat = 0.55
    var timeoutSec: TimeInterval = 0.45
    var mirror: Bool = true
    var screenIndex: Int = 0

    var connected: Bool = false
    var targetX: CGFloat = 0.5
    var targetY: CGFloat = 0.5
    var pinching: Bool = false
    var strength: CGFloat = 0.0
    var updatedAt: TimeInterval = 0.0
    var sourceKey: String = ""
}

func parseHexColor(_ hex: String) -> NSColor {
    var clean = hex.trimmingCharacters(in: .whitespacesAndNewlines)
    if clean.hasPrefix("#") { clean.removeFirst() }
    guard clean.count == 6, let val = UInt32(clean, radix: 16) else {
        return NSColor(calibratedRed: 1.0, green: 0.23, blue: 0.19, alpha: 1.0)
    }
    let r = CGFloat((val >> 16) & 0xFF) / 255.0
    let g = CGFloat((val >> 8) & 0xFF) / 255.0
    let b = CGFloat(val & 0xFF) / 255.0
    return NSColor(calibratedRed: r, green: g, blue: b, alpha: 1.0)
}

final class LaserCanvasView: NSView {
    let state: LaserState
    let baseColor: NSColor
    private var curX: CGFloat = 0.0
    private var curY: CGFloat = 0.0
    private var initialized: Bool = false
    private var trail: [NSPoint] = []

    init(frame: NSRect, state: LaserState) {
        self.state = state
        self.baseColor = parseHexColor(state.colorHex)
        super.init(frame: frame)
        self.wantsLayer = true
        self.layer?.backgroundColor = NSColor.clear.cgColor
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }
    override var isFlipped: Bool { true }
    override var isOpaque: Bool { false }

    func tick() {
        let now = Date().timeIntervalSince1970
        let fresh = state.updatedAt > 0 && (now - state.updatedAt) < state.timeoutSec
        if fresh {
            let nx = state.mirror ? (1.0 - state.targetX) : state.targetX
            let tx = nx * bounds.width
            let ty = state.targetY * bounds.height
            if !initialized {
                curX = tx
                curY = ty
                initialized = true
            } else {
                curX += (tx - curX) * state.follow
                curY += (ty - curY) * state.follow
            }
            if state.trailMax > 0 {
                trail.append(NSPoint(x: curX, y: curY))
                if trail.count > state.trailMax {
                    trail.removeFirst(trail.count - state.trailMax)
                }
            }
        } else {
            if initialized || !trail.isEmpty {
                initialized = false
                trail.removeAll()
            }
        }
        needsDisplay = true
    }

    override func draw(_ dirtyRect: NSRect) {
        guard let ctx = NSGraphicsContext.current?.cgContext else { return }
        ctx.clear(bounds)
        guard initialized else { return }

        if !trail.isEmpty {
            for (idx, pt) in trail.enumerated() {
                let frac = CGFloat(idx + 1) / CGFloat(max(trail.count, 1))
                ctx.setFillColor(baseColor.withAlphaComponent(0.18 * frac).cgColor)
                ctx.fillEllipse(in: CGRect(x: pt.x - 2.5, y: pt.y - 2.5, width: 5.0, height: 5.0))
            }
        }

        let core = state.coreRadius * (1.0 + 0.35 * state.strength)
        let halo = core * (state.pinching ? 2.4 : 3.4)
        ctx.setStrokeColor(baseColor.withAlphaComponent(state.pinching ? 0.92 : 0.65).cgColor)
        ctx.setLineWidth(state.pinching ? 4.0 : 2.0)
        ctx.strokeEllipse(in: CGRect(x: curX - halo, y: curY - halo, width: halo * 2, height: halo * 2))

        ctx.setFillColor(baseColor.cgColor)
        ctx.fillEllipse(in: CGRect(x: curX - core, y: curY - core, width: core * 2, height: core * 2))
    }
}

final class PointerWSClient {
    let state: LaserState
    private var task: URLSessionWebSocketTask?
    private let session: URLSession

    init(state: LaserState) {
        self.state = state
        let cfg = URLSessionConfiguration.default
        cfg.connectionProxyDictionary = [:]
        self.session = URLSession(configuration: cfg)
    }

    func start() { connect() }

    private func connect() {
        guard let url = URL(string: state.wsUrl) else { return }
        let ws = session.webSocketTask(with: url)
        self.task = ws
        ws.resume()
        ws.send(.string("{\"action\":\"subscribe\"}")) { [weak self] err in
            DispatchQueue.main.async { self?.state.connected = (err == nil) }
        }
        receiveNext(ws)
    }

    private func receiveNext(_ ws: URLSessionWebSocketTask) {
        ws.receive { [weak self] result in
            guard let self = self else { return }
            switch result {
            case .success(let message):
                if case .string(let text) = message { self.handleJSON(text) }
                self.receiveNext(ws)
            case .failure:
                DispatchQueue.main.async {
                    self.state.connected = false
                    self.state.updatedAt = 0
                }
                DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { self.connect() }
            }
        }
    }

    private func handleJSON(_ text: String) {
        guard let data = text.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let frames = obj["frames"] as? [[String: Any]] else { return }
        let src = (obj["source"] as? String) ?? ""
        DispatchQueue.main.async {
            let now = Date().timeIntervalSince1970
            for f in frames {
                let h = (f["hand"] as? String) ?? ""
                if self.state.hand != "Any" && h != self.state.hand { continue }
                let key = "\(src):\(h)"
                if !self.state.sourceKey.isEmpty && self.state.sourceKey != key && (now - self.state.updatedAt) < 0.45 {
                    continue
                }
                if (f["type"] as? String) == "pointer_lost" {
                    self.state.updatedAt = 0
                } else {
                    let xa = (f["xa"] as? Double) ?? (f["x"] as? Double) ?? 0.5
                    let ya = (f["ya"] as? Double) ?? (f["y"] as? Double) ?? 0.5
                    self.state.targetX = CGFloat(xa)
                    self.state.targetY = CGFloat(ya)
                    self.state.pinching = (f["pinching"] as? Bool) ?? false
                    self.state.strength = CGFloat((f["strength"] as? Double) ?? 0.0)
                    self.state.sourceKey = key
                    self.state.updatedAt = now
                }
            }
        }
    }
}

let state = LaserState()
var idx = 1
let argv = CommandLine.arguments
while idx < argv.count {
    let arg = argv[idx]
    let nextVal = (idx + 1 < argv.count) ? argv[idx + 1] : ""
    switch arg {
    case "--ws-url": state.wsUrl = nextVal; idx += 1
    case "--hand": state.hand = nextVal; idx += 1
    case "--color": state.colorHex = nextVal; idx += 1
    case "--size": state.coreRadius = CGFloat(Double(nextVal) ?? 7.0); idx += 1
    case "--trail": state.trailMax = Int(nextVal) ?? 8; idx += 1
    case "--follow": state.follow = CGFloat(Double(nextVal) ?? 0.55); idx += 1
    case "--timeout": state.timeoutSec = Double(nextVal) ?? 0.45; idx += 1
    case "--screen": state.screenIndex = max(0, Int(nextVal) ?? 0); idx += 1
    case "--no-mirror": state.mirror = false
    default: break
    }
    idx += 1
}

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let screens = NSScreen.screens
let chosenScreen = screens.isEmpty ? nil : screens[min(state.screenIndex, screens.count - 1)]
let frame = chosenScreen?.frame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)

let panel = NSPanel(
    contentRect: frame,
    styleMask: [.borderless, .nonactivatingPanel],
    backing: .buffered,
    defer: false
)
panel.isOpaque = false
panel.backgroundColor = .clear
panel.hasShadow = false
panel.ignoresMouseEvents = true  // True click-through across all macOS windows & full-screen Spaces!
panel.level = .screenSaver
panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]

let view = LaserCanvasView(frame: NSRect(origin: .zero, size: frame.size), state: state)
panel.contentView = view
panel.orderFrontRegardless()

let client = PointerWSClient(state: state)
client.start()

Timer.scheduledTimer(withTimeInterval: 1.0 / 60.0, repeats: true) { _ in view.tick() }
signal(SIGINT) { _ in exit(0) }
signal(SIGTERM) { _ in exit(0) }
app.run()
