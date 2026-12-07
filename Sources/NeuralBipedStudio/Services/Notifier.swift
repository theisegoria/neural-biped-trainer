import Foundation
import UserNotifications

/// Posts user notifications for finished and failed runs. Tests and previews use a recording fake.
@MainActor protocol Notifying: AnyObject {
    func post(title: String, body: String, identifier: String)
}

/// Notification Center, when the app is a bundle (an unbundled `swift run` binary cannot use it, and stays quiet).
/// Asks for permission the first time it posts.
@MainActor final class SystemNotifier: Notifying {
    private var authorized: Bool?

    /// Whether this process can use Notification Center at all.
    static var isAvailable: Bool { Bundle.main.bundleIdentifier != nil && Bundle.main.bundleURL.pathExtension == "app" }

    func post(title: String, body: String, identifier: String) {
        guard Self.isAvailable else { return }
        let content = UNMutableNotificationContent()
        content.title = title
        content.body = body
        content.sound = nil
        let request = UNNotificationRequest(identifier: identifier, content: content, trigger: nil)
        Task {
            let center = UNUserNotificationCenter.current()
            if authorized == nil {
                authorized = (try? await center.requestAuthorization(options: [.alert])) ?? false
            }
            guard authorized == true else { return }
            try? await center.add(request)
        }
    }
}

@MainActor final class SilentNotifier: Notifying {
    func post(title: String, body: String, identifier: String) {}
}
