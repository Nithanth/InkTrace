// inktrace-demogen · renders synthetic form states as JPEGs for demo episodes.
// usage: inktrace-demogen <outdir>   — writes empty.jpg, a7.jpg, oak.jpg, err.jpg, corrected.jpg, saved.jpg
import Foundation
import AppKit

let W: CGFloat = 1000, H: CGFloat = 800

func text(_ str: String, at point: NSPoint, size: CGFloat, color: NSColor, bold: Bool = false) {
    let font = bold ? NSFont.boldSystemFont(ofSize: size) : NSFont.systemFont(ofSize: size)
    str.draw(at: point, withAttributes: [.font: font, .foregroundColor: color])
}

func inputBox(_ rect: NSRect, content: String, focused: Bool, invalid: Bool) {
    NSColor.white.setFill()
    NSBezierPath(roundedRect: rect, xRadius: 8, yRadius: 8).fill()
    let border = invalid ? NSColor.systemRed : (focused ? NSColor.systemBlue : NSColor.lightGray)
    border.setStroke()
    let path = NSBezierPath(roundedRect: rect, xRadius: 8, yRadius: 8)
    path.lineWidth = focused || invalid ? 2.5 : 1.5
    path.stroke()
    if !content.isEmpty {
        text(content, at: NSPoint(x: rect.minX + 12, y: rect.midY - 11), size: 16, color: .black)
    } else {
        text("e.g. A07", at: NSPoint(x: rect.minX + 12, y: rect.midY - 11), size: 16, color: .lightGray)
    }
}

func render(code: String, team: String, banner: String?, bannerIsError: Bool, focus: Int) -> NSBitmapImageRep? {
    guard let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(W), pixelsHigh: Int(H),
                                     bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                     colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0) else { return nil }
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)

    NSColor(red: 0.965, green: 0.965, blue: 0.955, alpha: 1).setFill()
    NSRect(x: 0, y: 0, width: W, height: H).fill()

    // card (flip coordinates: draw with y up, form near vertical center)
    let card = NSRect(x: 220, y: 130, width: 560, height: 560)
    NSColor.white.setFill()
    NSBezierPath(roundedRect: card, xRadius: 12, yRadius: 12).fill()
    NSColor.lightGray.withAlphaComponent(0.4).setStroke()
    NSBezierPath(roundedRect: card, xRadius: 12, yRadius: 12).stroke()

    text("Review submission", at: NSPoint(x: 250, y: 630), size: 22, color: .black, bold: true)

    text("Review code", at: NSPoint(x: 250, y: 580), size: 14, color: .darkGray, bold: true)
    inputBox(NSRect(x: 250, y: 530, width: 500, height: 42), content: code,
             focused: focus == 1, invalid: bannerIsError && banner != nil)
    text("Letter followed by two digits.", at: NSPoint(x: 250, y: 508), size: 12, color: .gray)

    text("Team", at: NSPoint(x: 250, y: 462), size: 14, color: .darkGray, bold: true)
    inputBox(NSRect(x: 250, y: 412, width: 500, height: 42), content: team, focused: focus == 2, invalid: false)

    // save button
    let btn = NSRect(x: 250, y: 340, width: 130, height: 44)
    NSColor(red: 0.20, green: 0.38, blue: 0.92, alpha: 1).setFill()
    NSBezierPath(roundedRect: btn, xRadius: 8, yRadius: 8).fill()
    text("Save", at: NSPoint(x: 294, y: 353), size: 16, color: .white, bold: true)

    if let banner {
        let bg = NSRect(x: 250, y: 200, width: 500, height: 60)
        if bannerIsError {
            NSColor(red: 0.99, green: 0.92, blue: 0.92, alpha: 1).setFill()
        } else {
            NSColor(red: 0.91, green: 0.97, blue: 0.93, alpha: 1).setFill()
        }
        NSBezierPath(roundedRect: bg, xRadius: 8, yRadius: 8).fill()
        text(banner, at: NSPoint(x: 266, y: 222), size: 13,
             color: bannerIsError ? NSColor.systemRed : NSColor(red: 0.1, green: 0.42, blue: 0.2, alpha: 1))
    }
    NSGraphicsContext.restoreGraphicsState()
    return rep
}

let args = CommandLine.arguments
guard args.count >= 2 else {
    FileHandle.standardError.write("usage: inktrace-demogen <outdir>\n".data(using: .utf8)!)
    exit(2)
}
let out = args[1]
let states: [(String, String, String, String?, Bool, Int)] = [
    // filename, code, team, banner, isError, focus
    ("empty", "", "", nil, true, 0),
    ("a7", "A7", "", nil, true, 1),
    ("oak", "A7", "Oak", nil, true, 2),
    ("err", "A7", "Oak", "Review code must be one letter and two digits (e.g. A07).", true, 0),
    ("corrected", "A07", "Oak", "Review code must be one letter and two digits (e.g. A07).", true, 1),
    ("saved", "A07", "Oak", "Saved — review A07 for team Oak.", false, 0),
]
var ok = true
for (name, code, team, banner, isErr, focus) in states {
    guard let rep = render(code: code, team: team, banner: banner, bannerIsError: isErr, focus: focus),
          let jpeg = rep.representation(using: .jpeg, properties: [.compressionFactor: 0.85]) else {
        ok = false
        continue
    }
    try? jpeg.write(to: URL(fileURLWithPath: out + "/" + name + ".jpg"))
}
print(ok ? "ok" : "partial")
