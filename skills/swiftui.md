# Swift & SwiftUI (macOS / iOS) Quick Facts
- Prefer `@Observable` (Observation framework) on modern macOS/iOS over unnecessary `ObservableObject` boilerplate.
- Keep UI updates on `@MainActor`; run subprocesses and heavy I/O off the main thread.
- Prefer native macOS APIs (`ScreenCaptureKit`, `AVAudioEngine`, `Speech`, `AXUIElement`) over heavy third-party runtimes.
- Keep code modular and small; handle errors explicitly instead of force-unwrapping (`!`).
