import AppKit
import WebKit

func text(_ key: String) -> String {
    NSLocalizedString(key, comment: "")
}

final class Studio: NSObject, NSApplicationDelegate, WKScriptMessageHandler, WKNavigationDelegate {
    private let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1100, height: 760),
                                  styleMask: [.titled, .closable, .resizable, .miniaturizable],
                                  backing: .buffered, defer: false)
    private let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
    private let summary = NSMenuItem()
    private let share = NSMenuItem()
    private let child = Process()
    private let input = Pipe()
    private let page = WKWebView()
    private var start: URL?
    private var quitting = false

    func applicationDidFinishLaunching(_ notification: Notification) {
        window.title = ProcessInfo.processInfo.processName
        window.minSize = NSSize(width: 520, height: 540)
        window.isReleasedWhenClosed = false
        window.center()
        let progress = NSTextField(wrappingLabelWithString: text("loading"))
        progress.alignment = .center
        progress.frame = window.contentView!.bounds.insetBy(dx: 30, dy: 300)
        window.contentView!.addSubview(progress)
        page.configuration.userContentController.add(self, name: "network")
        page.navigationDelegate = self
        menus()
        reveal()
        let output = Pipe()
        let errors = Pipe()
        child.executableURL = URL(fileURLWithPath: "/bin/sh")
        child.arguments = [Bundle.main.url(forResource: "install", withExtension: "sh")!.path, "--native"]
        child.environment = ProcessInfo.processInfo.environment.merging([
            "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        ]) { _, new in new }
        child.standardInput = input
        child.standardOutput = output
        child.standardError = errors
        do {
            try child.run()
        } catch {
            fail(error.localizedDescription)
            return
        }
        DispatchQueue.global().async {
            let diagnostics = errors.fileHandleForReading.readDataToEndOfFile()
            self.child.waitUntilExit()
            DispatchQueue.main.async {
                if self.quitting {
                    NSApp.reply(toApplicationShouldTerminate: true)
                } else if self.child.terminationStatus != 0 || self.start == nil {
                    self.fail(String(decoding: diagnostics, as: UTF8.self))
                } else {
                    NSApp.terminate(nil)
                }
            }
        }
        DispatchQueue.global().async {
            var line = Data()
            let source = output.fileHandleForReading
            while true {
                let part = source.readData(ofLength: 1)
                if part.isEmpty { return }
                if part.first == 10 { break }
                line.append(part)
            }
            DispatchQueue.main.async {
                guard let url = URL(string: String(decoding: line, as: UTF8.self)),
                      url.host == "127.0.0.1", url.scheme == "http", url.port != nil, url.fragment != nil else {
                    self.fail(text("failure"))
                    return
                }
                self.start = url
                self.window.contentView = self.page
                self.page.load(URLRequest(url: url))
            }
            while !source.availableData.isEmpty {}
        }
    }

    private func menus() {
        let bar = NSMenu()
        let app = NSMenu()
        let edit = NSMenu()
        bar.addItem(withTitle: window.title, action: nil, keyEquivalent: "").submenu = app
        bar.addItem(withTitle: text("edit"), action: nil, keyEquivalent: "").submenu = edit
        for (key, selector, shortcut) in [("cut", "cut:", "x"), ("copy", "copy:", "c"),
                                          ("paste", "paste:", "v"), ("all", "selectAll:", "a")] {
            edit.addItem(withTitle: text(key), action: NSSelectorFromString(selector), keyEquivalent: shortcut)
        }
        app.addItem(withTitle: text("quit"), action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        NSApp.mainMenu = bar
        let menu = NSMenu()
        menu.autoenablesItems = false
        summary.isEnabled = false
        summary.title = text("loading")
        menu.addItem(summary)
        menu.addItem(withTitle: text("open"), action: #selector(reveal), keyEquivalent: "").target = self
        share.target = self
        share.action = #selector(toggle)
        share.isHidden = true
        menu.addItem(share)
        menu.addItem(.separator())
        menu.addItem(withTitle: text("quit"), action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q").target = NSApp
        item.button?.image = NSImage(systemSymbolName: "network",
                                     accessibilityDescription: window.title)
        item.menu = menu
    }

    @objc func reveal() {
        NSApp.activate(ignoringOtherApps: true)
        window.makeKeyAndOrderFront(nil)
    }

    @objc func toggle() {
        page.evaluateJavaScript("document.getElementById('pause').click()")
    }

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.frameInfo.isMainFrame, let dto = message.body as? [String: Any],
              let title = dto["summary"] as? String, let enabled = dto["enabled"] as? Bool,
              let action = dto["action"] as? String else { return }
        summary.title = title
        share.title = action
        share.isHidden = !enabled
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        decisionHandler(action.request.url == start && action.navigationType == .other ? .allow : .cancel)
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        fail(error.localizedDescription)
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        fail(text("failure"))
    }

    private func fail(_ message: String) {
        let alert = NSAlert()
        alert.messageText = text("failure")
        alert.informativeText = message
        alert.runModal()
        NSApp.terminate(nil)
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        reveal()
        return true
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        if !child.isRunning { return .terminateNow }
        quitting = true
        input.fileHandleForWriting.closeFile()
        return .terminateLater
    }
}

let app = NSApplication.shared
let studio = Studio()
app.delegate = studio
app.setActivationPolicy(.regular)
app.run()
