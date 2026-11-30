import Cocoa
import Foundation

// MARK: - Data Models

struct HandOrbState {
    var detected: Bool = false
    var label: String = ""
    var zh: String = "未检测"
    var funcZh: String = "--"
    var confidence: CGFloat = 0.0
    var motionEnergy: CGFloat = 0.0
    var isDynamic: Bool = false
    var triggered: Bool = false

    // Smoothly interpolated animation state
    var displayLevel: CGFloat = 0.0
    var pulseProgress: CGFloat = 1.0
}

struct DisplayOptions {
    var showFunction: Bool = true
    var showGesture: Bool = true
    var showLiquid: Bool = true
    var showAccuracyText: Bool = true
    var showHandTitle: Bool = true
}

final class OverlayStore {
    var connected: Bool = false
    var controlEnabled: Bool = true
    var display = DisplayOptions()
    var left = HandOrbState()
    var right = HandOrbState()
    var twoHandActive: Bool = false
    var twoHandZh: String = ""
    var twoHandFuncZh: String = ""
    var masterAlpha: CGFloat = 0.86
    var hovered: Bool = false
    var closeHovered: Bool = false
}

// MARK: - Unified Single Circular Orb View (Split Left / Right Hemispheres)

final class UnifiedOrbOverlayView: NSView {
    let store: OverlayStore
    var onClose: (() -> Void)?
    var onToggleControl: (() -> Void)?
    var onToggleDisplayField: ((String) -> Void)?
    var onResetPosition: (() -> Void)?

    private let orbDiameter: CGFloat = 172.0
    private let pad: CGFloat = 14.0
    private var phase: CGFloat = 0.0
    private var trackingAreaRef: NSTrackingArea?
    private var dragStartMouse: NSPoint?
    private var dragStartOrigin: NSPoint?

    init(frame: NSRect, store: OverlayStore) {
        self.store = store
        super.init(frame: frame)
        self.wantsLayer = true
        self.layer?.backgroundColor = NSColor.clear.cgColor
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override var isFlipped: Bool { true }
    override var isOpaque: Bool { false }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let existing = trackingAreaRef {
            removeTrackingArea(existing)
        }
        let area = NSTrackingArea(
            rect: bounds,
            options: [.mouseEnteredAndExited, .mouseMoved, .activeAlways, .inVisibleRect],
            owner: self,
            userInfo: nil
        )
        addTrackingArea(area)
        trackingAreaRef = area
    }

    private var orbRect: NSRect {
        NSRect(x: pad, y: pad, width: orbDiameter, height: orbDiameter)
    }

    private var closeButtonRect: NSRect {
        let r = orbDiameter * 0.5
        let cx = orbRect.midX + r * 0.707
        let cy = orbRect.midY - r * 0.707
        return NSRect(x: cx - 11.0, y: cy - 11.0, width: 22.0, height: 22.0)
    }

    func stepAnimation(dt: CGFloat) {
        let dynBoost: CGFloat = (store.left.isDynamic || store.right.isDynamic) ? 1.55 : 1.0
        phase += dt * 3.4 * dynBoost
        if phase > CGFloat.pi * 200.0 {
            phase -= CGFloat.pi * 200.0
        }

        updateHandAnim(&store.left, dt: dt)
        updateHandAnim(&store.right, dt: dt)
        needsDisplay = true
    }

    private func updateHandAnim(_ h: inout HandOrbState, dt: CGFloat) {
        let target: CGFloat
        if !store.connected || !h.detected || !store.display.showLiquid {
            target = 0.0
        } else {
            target = min(1.0, max(0.03, h.confidence))
        }
        let rate: CGFloat = min(1.0, dt * 11.0)
        h.displayLevel += (target - h.displayLevel) * rate
        if abs(target - h.displayLevel) < 0.001 {
            h.displayLevel = target
        }

        if h.triggered {
            h.pulseProgress = 0.0
            h.triggered = false
        } else if h.pulseProgress < 1.0 {
            h.pulseProgress = min(1.0, h.pulseProgress + dt * 2.4)
        }
    }

    // MARK: - Mouse & Context Menu Interaction

    override func mouseEntered(with event: NSEvent) {
        store.hovered = true
        needsDisplay = true
    }

    override func mouseExited(with event: NSEvent) {
        store.hovered = false
        store.closeHovered = false
        needsDisplay = true
    }

    override func mouseMoved(with event: NSEvent) {
        let pt = convert(event.locationInWindow, from: nil)
        let overClose = closeButtonRect.insetBy(dx: -3, dy: -3).contains(pt)
        if overClose != store.closeHovered {
            store.closeHovered = overClose
            needsDisplay = true
        }
    }

    override func mouseDown(with event: NSEvent) {
        let pt = convert(event.locationInWindow, from: nil)
        if store.hovered && closeButtonRect.insetBy(dx: -3, dy: -3).contains(pt) {
            onClose?()
            return
        }
        dragStartMouse = NSEvent.mouseLocation
        dragStartOrigin = window?.frame.origin
    }

    override func mouseDragged(with event: NSEvent) {
        guard let startMouse = dragStartMouse,
              let startOrigin = dragStartOrigin,
              let win = window else { return }
        let cur = NSEvent.mouseLocation
        let newOrigin = NSPoint(
            x: startOrigin.x + (cur.x - startMouse.x),
            y: startOrigin.y + (cur.y - startMouse.y)
        )
        win.setFrameOrigin(newOrigin)
    }

    override func mouseUp(with event: NSEvent) {
        dragStartMouse = nil
        dragStartOrigin = nil
    }

    override func scrollWheel(with event: NSEvent) {
        let delta = event.scrollingDeltaY * (event.hasPreciseScrollingDeltas ? 0.003 : 0.03)
        store.masterAlpha = min(0.98, max(0.38, store.masterAlpha + delta))
        needsDisplay = true
    }

    override func menu(for event: NSEvent) -> NSMenu? {
        let menu = NSMenu(title: "手势悬浮窗")
        let ctrlTitle = store.controlEnabled ? "暂停手势操控 (当前: 已开启)" : "恢复手势操控 (当前: 已暂停)"
        let toggleItem = NSMenuItem(title: ctrlTitle, action: #selector(handleToggleControl), keyEquivalent: "")
        toggleItem.target = self
        menu.addItem(toggleItem)

        menu.addItem(NSMenuItem.separator())

        let fieldItems: [(String, String, Bool)] = [
            ("显示：功能名称 (居中大字)", "show_function", store.display.showFunction),
            ("显示：手势类别 (下方小字)", "show_gesture", store.display.showGesture),
            ("显示：液体填充精度", "show_liquid", store.display.showLiquid),
            ("显示：精度百分比数值", "show_accuracy_text", store.display.showAccuracyText),
            ("显示：左右手标签", "show_hand_title", store.display.showHandTitle),
        ]
        for (title, key, isOn) in fieldItems {
            let item = NSMenuItem(title: title, action: #selector(handleToggleDisplay(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = key as NSString
            item.state = isOn ? .on : .off
            menu.addItem(item)
        }

        menu.addItem(NSMenuItem.separator())

        let presets: [(String, CGFloat)] = [
            ("透明度：高透 (55%)", 0.55),
            ("透明度：标准半透 (85%)", 0.85),
            ("透明度：清晰 (96%)", 0.96),
        ]
        for (title, val) in presets {
            let item = NSMenuItem(title: title, action: #selector(handleSetAlpha(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = NSNumber(value: Double(val))
            if abs(store.masterAlpha - val) < 0.06 {
                item.state = .on
            }
            menu.addItem(item)
        }

        menu.addItem(NSMenuItem.separator())
        let resetItem = NSMenuItem(title: "重置位置到屏幕右上角", action: #selector(handleResetPos), keyEquivalent: "")
        resetItem.target = self
        menu.addItem(resetItem)

        let closeItem = NSMenuItem(title: "关闭圆形悬浮窗", action: #selector(handleClose), keyEquivalent: "")
        closeItem.target = self
        menu.addItem(closeItem)
        return menu
    }

    @objc private func handleToggleControl() { onToggleControl?() }
    @objc private func handleResetPos() { onResetPosition?() }
    @objc private func handleClose() { onClose?() }
    @objc private func handleToggleDisplay(_ sender: NSMenuItem) {
        if let field = sender.representedObject as? NSString {
            onToggleDisplayField?(field as String)
        }
    }
    @objc private func handleSetAlpha(_ sender: NSMenuItem) {
        if let num = sender.representedObject as? NSNumber {
            store.masterAlpha = CGFloat(num.doubleValue)
            needsDisplay = true
        }
    }

    // MARK: - CoreGraphics Drawing (Single Unified Orb)

    override func draw(_ dirtyRect: NSRect) {
        guard let cg = NSGraphicsContext.current?.cgContext else { return }
        cg.clear(bounds)

        let rect = orbRect
        let alpha = store.masterAlpha
        let center = CGPoint(x: rect.midX, y: rect.midY)
        let radius = rect.width * 0.5

        // 1. Trigger pulse ripple around the unified orb
        let minPulse = min(store.left.pulseProgress, store.right.pulseProgress)
        if minPulse < 1.0 {
            let p = minPulse
            let pulseR = radius + p * 12.0
            let pulseAlpha = (1.0 - p) * 0.80 * alpha
            cg.saveGState()
            cg.setStrokeColor(CGColor(red: 0.204, green: 0.827, blue: 0.600, alpha: pulseAlpha))
            cg.setLineWidth(2.8 * (1.0 - p * 0.5))
            cg.strokeEllipse(in: CGRect(
                x: center.x - pulseR,
                y: center.y - pulseR,
                width: pulseR * 2.0,
                height: pulseR * 2.0
            ))
            cg.restoreGState()
        }

        // 2. Unified circular glass body + split Left/Right liquid hemispheres
        cg.saveGState()
        cg.addEllipse(in: rect)
        cg.clip()

        // Semi-transparent dark slate glass base
        cg.setFillColor(CGColor(red: 0.059, green: 0.090, blue: 0.165, alpha: 0.56 * alpha))
        cg.fill(rect)

        let leftHalfClip = NSRect(x: rect.minX, y: rect.minY, width: radius, height: rect.height)
        let rightHalfClip = NSRect(x: center.x, y: rect.minY, width: radius, height: rect.height)

        if store.display.showLiquid {
            drawHemisphereLiquid(
                cg: cg,
                orbRect: rect,
                halfClip: leftHalfClip,
                state: store.left,
                primaryRGB: (0.024, 0.714, 0.831),   // #06b6d4
                lightRGB: (0.220, 0.741, 0.973),     // #38bdf8
                phaseOffset: 0.0
            )
            drawHemisphereLiquid(
                cg: cg,
                orbRect: rect,
                halfClip: rightHalfClip,
                state: store.right,
                primaryRGB: (0.918, 0.345, 0.047),   // #ea580c
                lightRGB: (0.984, 0.573, 0.235),     // #fb923c
                phaseOffset: 1.85
            )
        }

        // Subtle vertical center glass divider inside the sphere
        cg.saveGState()
        cg.setStrokeColor(CGColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 0.20 * alpha))
        cg.setLineWidth(1.0)
        cg.move(to: CGPoint(x: center.x, y: rect.minY + 12.0))
        cg.addLine(to: CGPoint(x: center.x, y: rect.maxY - 12.0))
        cg.strokePath()
        cg.restoreGState()

        // Top spherical glass specular highlight
        let glossRect = NSRect(
            x: rect.minX + rect.width * 0.16,
            y: rect.minY + rect.height * 0.04,
            width: rect.width * 0.68,
            height: rect.height * 0.32
        )
        let cs = CGColorSpaceCreateDeviceRGB()
        let glossColors = [
            CGColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 0.16 * alpha),
            CGColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 0.0),
        ] as CFArray
        if let glossGrad = CGGradient(colorsSpace: cs, colors: glossColors, locations: [0.0, 1.0]) {
            cg.saveGState()
            cg.addEllipse(in: glossRect)
            cg.clip()
            cg.drawLinearGradient(
                glossGrad,
                start: CGPoint(x: center.x, y: glossRect.minY),
                end: CGPoint(x: center.x, y: glossRect.maxY),
                options: []
            )
            cg.restoreGState()
        }

        cg.restoreGState() // End circle clip

        // 3. Outer circular rim
        drawOuterRim(cg: cg, rect: rect, alpha: alpha)

        // 4. Configurable Typography inside Left & Right Hemispheres
        drawHemisphereStack(
            in: NSRect(x: rect.minX + 6.0, y: rect.minY, width: radius - 9.0, height: rect.height),
            title: "左手",
            titleAccent: NSColor(calibratedRed: 0.35, green: 0.88, blue: 0.99, alpha: 0.92 * alpha),
            state: store.left,
            alpha: alpha
        )
        drawHemisphereStack(
            in: NSRect(x: center.x + 3.0, y: rect.minY, width: radius - 9.0, height: rect.height),
            title: "右手",
            titleAccent: NSColor(calibratedRed: 0.99, green: 0.68, blue: 0.36, alpha: 0.92 * alpha),
            state: store.right,
            alpha: alpha
        )

        // Top-pole status pill when control is paused or disconnected
        if !store.connected {
            drawCenterPill(
                cg: cg,
                text: "连接中...",
                center: CGPoint(x: center.x, y: rect.minY + 19.0),
                bg: CGColor(red: 0.09, green: 0.13, blue: 0.22, alpha: 0.82 * alpha),
                fg: NSColor(calibratedWhite: 0.88, alpha: 0.90 * alpha),
                fontSize: 9.5
            )
        } else if !store.controlEnabled {
            drawCenterPill(
                cg: cg,
                text: "⏸ 已暂停",
                center: CGPoint(x: center.x, y: rect.minY + 19.0),
                bg: CGColor(red: 0.45, green: 0.25, blue: 0.04, alpha: 0.86 * alpha),
                fg: NSColor(calibratedRed: 1.0, green: 0.86, blue: 0.42, alpha: 0.96 * alpha),
                fontSize: 9.5
            )
        }

        // Exact bullseye unified badge when a two-hand combo is active
        if store.connected && store.twoHandActive {
            let pillText: String
            if store.display.showFunction && !store.twoHandFuncZh.isEmpty {
                pillText = store.twoHandFuncZh
            } else if store.display.showGesture && !store.twoHandZh.isEmpty {
                pillText = store.twoHandZh
            } else {
                pillText = ""
            }
            if !pillText.isEmpty {
                drawCenterPill(
                    cg: cg,
                    text: pillText,
                    center: center,
                    bg: CGColor(red: 0.06, green: 0.10, blue: 0.20, alpha: 0.92 * alpha),
                    fg: NSColor(calibratedRed: 0.82, green: 0.76, blue: 1.0, alpha: min(1.0, alpha + 0.1)),
                    fontSize: 14.0,
                    borderColor: CGColor(red: 0.65, green: 0.55, blue: 0.98, alpha: 0.88 * alpha)
                )
            }
        }

        if store.hovered {
            drawCloseButton(cg: cg, rect: closeButtonRect, highlighted: store.closeHovered)
        }
    }

    private struct TextRowSpec {
        let text: String
        let font: NSFont
        let color: NSColor
        let shadowAlpha: CGFloat
        let height: CGFloat
    }

    private func drawHemisphereStack(
        in colRect: NSRect,
        title: String,
        titleAccent: NSColor,
        state: HandOrbState,
        alpha: CGFloat
    ) {
        let active = store.connected && state.detected
        let disp = store.display
        var rows: [TextRowSpec] = []

        if disp.showHandTitle {
            rows.append(TextRowSpec(
                text: title,
                font: NSFont.systemFont(ofSize: 10.5, weight: .bold),
                color: active ? titleAccent : NSColor(calibratedWhite: 0.84, alpha: 0.58 * alpha),
                shadowAlpha: 0.78 * alpha,
                height: 14.0
            ))
        }

        if disp.showFunction {
            let funcText: String
            if !store.connected {
                funcText = "--"
            } else if !state.detected {
                funcText = "--"
            } else {
                funcText = state.funcZh.isEmpty ? "待命" : state.funcZh
            }
            let isMappedCmd = active && funcText != "待命" && funcText != "待机" && funcText != "--"
            let fSize: CGFloat = funcText.count >= 4 ? 13.5 : (funcText.count == 3 ? 15.5 : 17.0)
            let fColor: NSColor
            if !active {
                fColor = NSColor(calibratedWhite: 0.80, alpha: 0.48 * alpha)
            } else if isMappedCmd {
                fColor = NSColor(calibratedWhite: 1.0, alpha: min(1.0, 0.98 * alpha + 0.08))
            } else {
                fColor = NSColor(calibratedWhite: 0.92, alpha: 0.84 * alpha)
            }
            rows.append(TextRowSpec(
                text: funcText,
                font: NSFont.systemFont(ofSize: fSize, weight: active ? .heavy : .semibold),
                color: fColor,
                shadowAlpha: 0.92 * alpha,
                height: 22.0
            ))
        }

        if disp.showGesture {
            let gText: String
            if !store.connected {
                gText = "未连接"
            } else if !state.detected {
                gText = "未检测"
            } else {
                gText = state.zh
            }
            rows.append(TextRowSpec(
                text: gText,
                font: NSFont.systemFont(ofSize: 11.0, weight: .medium),
                color: active
                    ? NSColor(calibratedWhite: 0.94, alpha: 0.84 * alpha)
                    : NSColor(calibratedWhite: 0.76, alpha: 0.52 * alpha),
                shadowAlpha: 0.84 * alpha,
                height: 15.0
            ))
        }

        if disp.showAccuracyText {
            let pctStr = active ? "\(Int((state.confidence * 100.0).rounded()))%" : "--%"
            rows.append(TextRowSpec(
                text: pctStr,
                font: NSFont.monospacedDigitSystemFont(ofSize: 11.0, weight: .bold),
                color: active
                    ? NSColor(calibratedWhite: 0.96, alpha: 0.88 * alpha)
                    : NSColor(calibratedWhite: 0.70, alpha: 0.45 * alpha),
                shadowAlpha: 0.80 * alpha,
                height: 14.0
            ))
        }

        guard !rows.isEmpty else { return }
        let gap: CGFloat = 3.0
        let totalH = rows.reduce(0.0) { $0 + $1.height } + gap * CGFloat(rows.count - 1)
        var curY = colRect.midY - totalH * 0.5

        for row in rows {
            drawRowText(row, x: colRect.minX, width: colRect.width, topY: curY)
            curY += row.height + gap
        }
    }

    private func drawRowText(_ spec: TextRowSpec, x: CGFloat, width: CGFloat, topY: CGFloat) {
        let shadow = NSShadow()
        shadow.shadowColor = NSColor(calibratedRed: 0.01, green: 0.02, blue: 0.08, alpha: spec.shadowAlpha)
        shadow.shadowBlurRadius = 4.5
        shadow.shadowOffset = NSSize(width: 0, height: -1)

        let paragraph = NSMutableParagraphStyle()
        paragraph.alignment = .center

        let attrs: [NSAttributedString.Key: Any] = [
            .font: spec.font,
            .foregroundColor: spec.color,
            .shadow: shadow,
            .paragraphStyle: paragraph,
        ]
        let attrStr = NSAttributedString(string: spec.text, attributes: attrs)
        let sz = attrStr.size()
        let drawRect = NSRect(
            x: x,
            y: topY + (spec.height - sz.height) * 0.5,
            width: width,
            height: sz.height + 2.0
        )
        attrStr.draw(in: drawRect)
    }

    private func drawHemisphereLiquid(
        cg: CGContext,
        orbRect: NSRect,
        halfClip: NSRect,
        state: HandOrbState,
        primaryRGB: (CGFloat, CGFloat, CGFloat),
        lightRGB: (CGFloat, CGFloat, CGFloat),
        phaseOffset: CGFloat
    ) {
        let lvl = state.displayLevel
        guard lvl > 0.004 else { return }

        let alpha = store.masterAlpha
        let waterY = orbRect.maxY - lvl * orbRect.height
        let baseAmp: CGFloat = state.isDynamic ? 4.6 : 2.8
        let edgeTaper = sin(min(1.0, max(0.0, lvl)) * CGFloat.pi)
        let amp = max(1.0, baseAmp * (0.35 + 0.65 * edgeTaper))

        cg.saveGState()
        cg.clip(to: halfClip)

        let backPath = buildWavePath(
            rect: orbRect,
            waterY: waterY - 1.4,
            amplitude: amp * 0.85,
            wavelength: orbRect.width * 0.75,
            phase: -phase * 0.85 + phaseOffset + 2.0
        )
        cg.saveGState()
        cg.addPath(backPath)
        cg.setFillColor(CGColor(red: lightRGB.0, green: lightRGB.1, blue: lightRGB.2, alpha: 0.34 * alpha))
        cg.fillPath()
        cg.restoreGState()

        let frontPath = buildWavePath(
            rect: orbRect,
            waterY: waterY,
            amplitude: amp,
            wavelength: orbRect.width * 0.66,
            phase: phase + phaseOffset
        )
        cg.saveGState()
        cg.addPath(frontPath)
        cg.clip()
        let cs = CGColorSpaceCreateDeviceRGB()
        let gradColors = [
            CGColor(red: lightRGB.0, green: lightRGB.1, blue: lightRGB.2, alpha: 0.74 * alpha),
            CGColor(red: primaryRGB.0, green: primaryRGB.1, blue: primaryRGB.2, alpha: 0.62 * alpha),
        ] as CFArray
        if let grad = CGGradient(colorsSpace: cs, colors: gradColors, locations: [0.0, 1.0]) {
            cg.drawLinearGradient(
                grad,
                start: CGPoint(x: halfClip.midX, y: max(orbRect.minY, waterY - amp)),
                end: CGPoint(x: halfClip.midX, y: orbRect.maxY),
                options: [.drawsBeforeStartLocation, .drawsAfterEndLocation]
            )
        }
        cg.restoreGState()

        let crestPath = buildWaveCrestPath(
            rect: orbRect,
            waterY: waterY,
            amplitude: amp,
            wavelength: orbRect.width * 0.66,
            phase: phase + phaseOffset
        )
        cg.saveGState()
        cg.addPath(crestPath)
        cg.setStrokeColor(CGColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 0.38 * alpha))
        cg.setLineWidth(1.3)
        cg.strokePath()
        cg.restoreGState()

        cg.restoreGState()
    }

    private func drawOuterRim(cg: CGContext, rect: NSRect, alpha: CGFloat) {
        let insetRect = rect.insetBy(dx: 1.0, dy: 1.0)
        if !store.connected {
            cg.saveGState()
            cg.setStrokeColor(CGColor(red: 0.58, green: 0.64, blue: 0.72, alpha: 0.40 * alpha))
            cg.setLineWidth(1.5)
            cg.strokeEllipse(in: insetRect)
            cg.restoreGState()
            return
        }
        if !store.controlEnabled {
            cg.saveGState()
            cg.setStrokeColor(CGColor(red: 0.96, green: 0.62, blue: 0.04, alpha: 0.78 * alpha))
            cg.setLineWidth(2.0)
            cg.strokeEllipse(in: insetRect)
            cg.restoreGState()
            return
        }

        cg.saveGState()
        cg.setStrokeColor(CGColor(red: 0.58, green: 0.64, blue: 0.72, alpha: 0.42 * alpha))
        cg.setLineWidth(1.5)
        cg.strokeEllipse(in: insetRect)
        cg.restoreGState()

        if store.left.detected {
            cg.saveGState()
            cg.clip(to: NSRect(x: rect.minX - 2, y: rect.minY - 2, width: rect.width * 0.5 + 2, height: rect.height + 4))
            cg.setStrokeColor(CGColor(red: 0.220, green: 0.741, blue: 0.973, alpha: 0.90 * alpha))
            cg.setLineWidth(2.2)
            cg.strokeEllipse(in: insetRect)
            cg.restoreGState()
        }

        if store.right.detected {
            cg.saveGState()
            cg.clip(to: NSRect(x: rect.midX, y: rect.minY - 2, width: rect.width * 0.5 + 2, height: rect.height + 4))
            cg.setStrokeColor(CGColor(red: 0.984, green: 0.573, blue: 0.235, alpha: 0.90 * alpha))
            cg.setLineWidth(2.2)
            cg.strokeEllipse(in: insetRect)
            cg.restoreGState()
        }
    }

    private func drawCenterPill(
        cg: CGContext,
        text: String,
        center: CGPoint,
        bg: CGColor,
        fg: NSColor,
        fontSize: CGFloat,
        borderColor: CGColor? = nil
    ) {
        let font = NSFont.systemFont(ofSize: fontSize, weight: .heavy)
        let attrs: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: fg]
        let attrStr = NSAttributedString(string: text, attributes: attrs)
        let sz = attrStr.size()
        let pillRect = CGRect(
            x: center.x - sz.width * 0.5 - 9.0,
            y: center.y - sz.height * 0.5 - 3.5,
            width: sz.width + 18.0,
            height: sz.height + 7.0
        )
        let path = CGPath(
            roundedRect: pillRect,
            cornerWidth: pillRect.height * 0.5,
            cornerHeight: pillRect.height * 0.5,
            transform: nil
        )
        cg.saveGState()
        cg.addPath(path)
        cg.setFillColor(bg)
        cg.fillPath()
        if let border = borderColor {
            cg.addPath(path)
            cg.setStrokeColor(border)
            cg.setLineWidth(1.4)
            cg.strokePath()
        }
        cg.restoreGState()
        attrStr.draw(at: NSPoint(x: center.x - sz.width * 0.5, y: center.y - sz.height * 0.5))
    }

    private func buildWavePath(
        rect: NSRect,
        waterY: CGFloat,
        amplitude: CGFloat,
        wavelength: CGFloat,
        phase: CGFloat
    ) -> CGPath {
        let path = CGMutablePath()
        let startX = rect.minX - 2.0
        let endX = rect.maxX + 2.0
        let k = (2.0 * CGFloat.pi) / max(16.0, wavelength)
        path.move(to: CGPoint(x: startX, y: rect.maxY + 4.0))
        var x = startX
        while x <= endX {
            let y = waterY + sin((x - rect.minX) * k + phase) * amplitude
            path.addLine(to: CGPoint(x: x, y: y))
            x += 3.0
        }
        path.addLine(to: CGPoint(x: endX, y: rect.maxY + 4.0))
        path.closeSubpath()
        return path
    }

    private func buildWaveCrestPath(
        rect: NSRect,
        waterY: CGFloat,
        amplitude: CGFloat,
        wavelength: CGFloat,
        phase: CGFloat
    ) -> CGPath {
        let path = CGMutablePath()
        let startX = rect.minX - 2.0
        let endX = rect.maxX + 2.0
        let k = (2.0 * CGFloat.pi) / max(16.0, wavelength)
        var first = true
        var x = startX
        while x <= endX {
            let y = waterY + sin((x - rect.minX) * k + phase) * amplitude
            if first {
                path.move(to: CGPoint(x: x, y: y))
                first = false
            } else {
                path.addLine(to: CGPoint(x: x, y: y))
            }
            x += 3.0
        }
        return path
    }

    private func drawCloseButton(cg: CGContext, rect: NSRect, highlighted: Bool) {
        cg.saveGState()
        cg.setFillColor(
            highlighted
                ? CGColor(red: 0.937, green: 0.267, blue: 0.267, alpha: 0.94)
                : CGColor(red: 0.094, green: 0.133, blue: 0.216, alpha: 0.84)
        )
        cg.fillEllipse(in: rect)
        cg.setStrokeColor(CGColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 0.85))
        cg.setLineWidth(1.7)
        let inset: CGFloat = 6.5
        cg.move(to: CGPoint(x: rect.minX + inset, y: rect.minY + inset))
        cg.addLine(to: CGPoint(x: rect.maxX - inset, y: rect.maxY - inset))
        cg.move(to: CGPoint(x: rect.maxX - inset, y: rect.minY + inset))
        cg.addLine(to: CGPoint(x: rect.minX + inset, y: rect.maxY - inset))
        cg.strokePath()
        cg.restoreGState()
    }
}

// MARK: - WebSocket Client & Application Controller

final class OverlayAppDelegate: NSObject, NSApplicationDelegate {
    private let wsURL: URL
    private let store = OverlayStore()
    private var panel: NSPanel!
    private var orbView: UnifiedOrbOverlayView!
    private var animTimer: Timer?
    private var lastTick: TimeInterval = CACurrentMediaTime()

    private var urlSession: URLSession!
    private var wsTask: URLSessionWebSocketTask?
    private var reconnectScheduled = false
    private var shuttingDown = false

    init(wsURL: URL) {
        self.wsURL = wsURL
        super.init()
        let cfg = URLSessionConfiguration.ephemeral
        cfg.connectionProxyDictionary = [:]
        self.urlSession = URLSession(configuration: cfg)
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let winSize = NSSize(width: 200.0, height: 200.0)
        let origin = defaultTopRightOrigin(size: winSize)
        let contentRect = NSRect(origin: origin, size: winSize)

        panel = NSPanel(
            contentRect: contentRect,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.level = .statusBar
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        panel.hidesOnDeactivate = false
        panel.isFloatingPanel = true

        orbView = UnifiedOrbOverlayView(frame: NSRect(origin: .zero, size: winSize), store: store)
        orbView.onClose = { [weak self] in self?.terminateCleanly() }
        orbView.onToggleControl = { [weak self] in self?.sendActionJSON("{\"action\":\"toggle_control\"}") }
        orbView.onToggleDisplayField = { [weak self] field in
            self?.sendActionJSON("{\"action\":\"toggle_display\",\"field\":\"\(field)\"}")
        }
        orbView.onResetPosition = { [weak self] in
            guard let self = self else { return }
            self.panel.setFrameOrigin(self.defaultTopRightOrigin(size: winSize))
        }

        panel.contentView = orbView
        panel.orderFrontRegardless()

        lastTick = CACurrentMediaTime()
        animTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 60.0, repeats: true) { [weak self] _ in
            guard let self = self else { return }
            let now = CACurrentMediaTime()
            let dt = CGFloat(min(0.1, max(0.001, now - self.lastTick)))
            self.lastTick = now
            self.orbView.stepAnimation(dt: dt)
        }
        if let animTimer = animTimer {
            RunLoop.main.add(animTimer, forMode: .common)
        }

        connectWebSocket()
    }

    private func defaultTopRightOrigin(size: NSSize) -> NSPoint {
        let screen = NSScreen.main ?? NSScreen.screens.first
        let vf = screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        return NSPoint(x: vf.maxX - size.width - 22.0, y: vf.maxY - size.height - 16.0)
    }

    private func connectWebSocket() {
        guard !shuttingDown else { return }
        wsTask?.cancel()
        let task = urlSession.webSocketTask(with: wsURL)
        wsTask = task
        task.resume()
        receiveNextMessage(from: task)
    }

    private func receiveNextMessage(from task: URLSessionWebSocketTask) {
        task.receive { [weak self] result in
            guard let self = self, !self.shuttingDown else { return }
            switch result {
            case .success(let message):
                let rawData: Data?
                switch message {
                case .string(let text):
                    rawData = text.data(using: .utf8)
                case .data(let d):
                    rawData = d
                @unknown default:
                    rawData = nil
                }
                if let data = rawData {
                    DispatchQueue.main.async {
                        self.store.connected = true
                        self.applyPayload(data)
                    }
                }
                self.receiveNextMessage(from: task)
            case .failure:
                DispatchQueue.main.async {
                    self.store.connected = false
                    self.store.left.detected = false
                    self.store.right.detected = false
                    self.store.twoHandActive = false
                    self.scheduleReconnect()
                }
            }
        }
    }

    private func scheduleReconnect() {
        guard !shuttingDown, !reconnectScheduled else { return }
        reconnectScheduled = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { [weak self] in
            guard let self = self, !self.shuttingDown else { return }
            self.reconnectScheduled = false
            self.connectWebSocket()
        }
    }

    private func applyPayload(_ data: Data) {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return }
        guard (obj["event"] as? String) == "overlay_state" else { return }

        if let ctrl = obj["control_enabled"] as? Bool {
            store.controlEnabled = ctrl
        }
        if let disp = obj["display"] as? [String: Any] {
            store.display.showFunction = (disp["show_function"] as? Bool) ?? true
            store.display.showGesture = (disp["show_gesture"] as? Bool) ?? true
            store.display.showLiquid = (disp["show_liquid"] as? Bool) ?? true
            store.display.showAccuracyText = (disp["show_accuracy_text"] as? Bool) ?? true
            store.display.showHandTitle = (disp["show_hand_title"] as? Bool) ?? true
        }
        if let leftDict = obj["Left"] as? [String: Any] {
            applyHandDict(leftDict, to: &store.left)
        }
        if let rightDict = obj["Right"] as? [String: Any] {
            applyHandDict(rightDict, to: &store.right)
        }
        if let th = obj["two_hand"] as? [String: Any] {
            store.twoHandActive = (th["active"] as? Bool) ?? false
            store.twoHandZh = (th["zh"] as? String) ?? ""
            store.twoHandFuncZh = (th["func_zh"] as? String) ?? ""
        } else {
            store.twoHandActive = false
            store.twoHandZh = ""
            store.twoHandFuncZh = ""
        }
    }

    private func applyHandDict(_ dict: [String: Any], to hand: inout HandOrbState) {
        hand.detected = (dict["detected"] as? Bool) ?? false
        hand.label = (dict["label"] as? String) ?? ""
        hand.zh = (dict["zh"] as? String) ?? "未检测"
        hand.funcZh = (dict["func_zh"] as? String) ?? "--"
        if let c = dict["confidence"] as? NSNumber {
            hand.confidence = CGFloat(c.doubleValue)
        } else {
            hand.confidence = 0.0
        }
        if let e = dict["motion_energy"] as? NSNumber {
            hand.motionEnergy = CGFloat(e.doubleValue)
        }
        hand.isDynamic = (dict["is_dynamic"] as? Bool) ?? false
        if (dict["triggered"] as? Bool) == true {
            hand.triggered = true
        }
    }

    private func sendActionJSON(_ jsonStr: String) {
        guard let task = wsTask else { return }
        task.send(.string(jsonStr)) { _ in }
    }

    func terminateCleanly() {
        shuttingDown = true
        animTimer?.invalidate()
        wsTask?.cancel(with: .goingAway, reason: nil)
        NSApplication.shared.terminate(nil)
    }
}

// MARK: - CLI Entry Point

func parseWSURL() -> URL {
    let args = CommandLine.arguments
    var urlStr = "ws://127.0.0.1:8000/ws/overlay"
    var i = 1
    while i < args.count {
        if args[i] == "--ws-url", i + 1 < args.count {
            urlStr = args[i + 1]
            i += 2
            continue
        }
        i += 1
    }
    return URL(string: urlStr) ?? URL(string: "ws://127.0.0.1:8000/ws/overlay")!
}

signal(SIGTERM, SIG_IGN)
signal(SIGINT, SIG_IGN)

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let delegate = OverlayAppDelegate(wsURL: parseWSURL())
app.delegate = delegate

let sigTermSrc = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
sigTermSrc.setEventHandler { delegate.terminateCleanly() }
sigTermSrc.resume()

let sigIntSrc = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
sigIntSrc.setEventHandler { delegate.terminateCleanly() }
sigIntSrc.resume()

app.run()
