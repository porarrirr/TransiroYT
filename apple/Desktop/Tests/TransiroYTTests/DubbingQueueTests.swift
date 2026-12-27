import Foundation
import Testing
@testable import TransiroYT

@MainActor @Test func videoURLInputExtractsLinksFromSharedText() {
    let share = "【华为星芒OSTA O1 Pro上手 新品牌阔直板给几分？-ビリビリ】 https://b23.tv/0GI8fRe　"
    #expect(FileDubbingView.parseURLTokens(share) == ["https://b23.tv/0GI8fRe"])
    #expect(FileDubbingView.parseURLTokens(share + "\nhttps://youtu.be/abcdefghijk") ==
        ["https://b23.tv/0GI8fRe", "https://youtu.be/abcdefghijk"])
    #expect(FileDubbingView.parseURLTokens("動画タイトルだけ").isEmpty)
}

private final class QueueProtocol: URLProtocol, @unchecked Sendable {
    nonisolated(unsafe) static var handler: ((URLRequest) -> (Int, [String: Any]))?
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func startLoading() {
        let (code, json) = Self.handler!(request)
        client?.urlProtocol(self, didReceive: HTTPURLResponse(url: request.url!, statusCode: code, httpVersion: nil, headerFields: nil)!, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: try! JSONSerialization.data(withJSONObject: json))
        client?.urlProtocolDidFinishLoading(self)
    }
    override func stopLoading() {}
}

@MainActor @Test func dubbingQueueAdvancesInOrderAndKeepsFailedRequests() async throws {
    let root = URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appendingPathComponent(".local/work/dubbing-queue/test")
    let data = root.appendingPathComponent(".local")
    try FileManager.default.createDirectory(at: data, withIntermediateDirectories: true)
    try "queue-test".write(to: data.appendingPathComponent("token"), atomically: true, encoding: .utf8)
    let configuration = URLSessionConfiguration.ephemeral
    configuration.protocolClasses = [QueueProtocol.self]
    let session = URLSession(configuration: configuration)
    defer { session.invalidateAndCancel(); QueueProtocol.handler = nil }
    nonisolated(unsafe) var state = "running"
    nonisolated(unsafe) var posts = 0
    nonisolated(unsafe) var reject = false
    nonisolated(unsafe) var progressUnavailable = false
    nonisolated(unsafe) var finishImmediately = false
    QueueProtocol.handler = { request in
        switch request.url!.path {
        case "/health":
            return (200, ["service": "transiroyt", "version": "0.5.0", "instance_id": "queue", "data_id": ServerHealth.dataID(for: data)])
        case "/api/status": return (200, ["ready": true, "problems": []])
        default:
            if request.httpMethod == "POST" {
                if reject { return (409, ["detail": "test rejection"]) }
                posts += 1
                state = finishImmediately ? "done" : "running"
            } else if progressUnavailable {
                return (503, ["detail": "progress temporarily unavailable"])
            }
            return (200, ["job": ["id": "job-\(posts)", "state": state, "stage": "prepare", "fraction": 0, "message": "test", "video": "input", "subtitles": "", "output": "output"], "models": ["llama_server": true, "gemma": true, "speaker_model": true, "separation_model": true, "indextts_model": true]])
        }
    }
    let store = BackendStore(session: session)
    store.projectURL = root
    await store.refresh()
    let first = FileDubbingRequest(output: "first.mp4", originalVolume: 0, dubVolume: 1, allowDownload: true, overwrite: false)
    var second = first
    second.output = "second.mp4"
    store.enqueueDubbing(first, title: "first")
    store.enqueueDubbing(second, title: "second")
    await store.refresh()
    #expect(posts == 0)
    progressUnavailable = true
    await store.refresh()
    #expect(store.fileDubbing?.job?.id == "job-0")
    #expect(store.fileDubbing?.job?.running == true)
    #expect(!store.connected && !store.canStartFileDubbing)
    #expect(store.dubbingQueue.map(\.title) == ["first", "second"])
    await store.startNextDubbing()
    #expect(posts == 0)
    progressUnavailable = false
    state = "done"
    await store.refresh()
    #expect(posts == 1)
    #expect(store.dubbingQueue.map(\.title) == ["second"])
    state = "error"
    await store.refresh()
    #expect(posts == 1 && store.dubbingQueue.count == 1)
    reject = true
    await store.startNextDubbing()
    #expect(store.dubbingQueue.count == 1)
    reject = false
    await store.startNextDubbing()
    #expect(posts == 2 && store.dubbingQueue.isEmpty)
    state = "done"
    await store.refresh()
    await store.refresh()
    #expect(posts == 2)

    // Completion can arrive in the refresh performed before submission returns.
    finishImmediately = true
    store.enqueueDubbing(first, title: "quick first")
    store.enqueueDubbing(second, title: "quick second")
    await store.startNextDubbing()
    #expect(posts == 3)
    #expect(store.dubbingQueue.map(\.title) == ["quick second"])
    await store.refresh()
    await store.refresh()
    #expect(posts == 4 && store.dubbingQueue.isEmpty)
}

@MainActor @Test func dubbingQueueReorderRemoveAndClear() {
    let store = BackendStore()
    let base = FileDubbingRequest(output: "out.mp4", originalVolume: 0, dubVolume: 1, allowDownload: true, overwrite: false)
    store.enqueueDubbing(base, title: "A")
    store.enqueueDubbing(base, title: "B")
    store.enqueueDubbing(base, title: "C")
    #expect(store.dubbingQueue.map(\.title) == ["A", "B", "C"])

    // Out-of-bounds moves do nothing.
    store.moveQueuedDubbing(from: 0, direction: -1)
    store.moveQueuedDubbing(from: 2, direction: 1)
    #expect(store.dubbingQueue.map(\.title) == ["A", "B", "C"])

    store.moveQueuedDubbing(from: 2, direction: -1)
    #expect(store.dubbingQueue.map(\.title) == ["A", "C", "B"])

    store.moveQueuedDubbing(from: 0, direction: 1)
    #expect(store.dubbingQueue.map(\.title) == ["C", "A", "B"])

    let targetID = store.dubbingQueue[1].id
    store.removeQueuedDubbing(targetID)
    #expect(store.dubbingQueue.map(\.title) == ["C", "B"])

    store.clearDubbingQueue()
    #expect(store.dubbingQueue.isEmpty)
}

private final class CancelQueueProtocol: URLProtocol, @unchecked Sendable {
    nonisolated(unsafe) static var handler: ((URLRequest) -> (Int, [String: Any]))?
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func startLoading() {
        let (code, json) = Self.handler!(request)
        client?.urlProtocol(self, didReceive: HTTPURLResponse(url: request.url!, statusCode: code, httpVersion: nil, headerFields: nil)!, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: try! JSONSerialization.data(withJSONObject: json))
        client?.urlProtocolDidFinishLoading(self)
    }
    override func stopLoading() {}
}

@MainActor @Test func cancelFileDubbingStopsJobWithoutStartingQueuedItem() async throws {
    let root = URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appendingPathComponent(".local/work/dubbing-queue/cancel-test")
    let data = root.appendingPathComponent(".local")
    try FileManager.default.createDirectory(at: data, withIntermediateDirectories: true)
    try "cancel-test".write(to: data.appendingPathComponent("token"), atomically: true, encoding: .utf8)
    let configuration = URLSessionConfiguration.ephemeral
    configuration.protocolClasses = [CancelQueueProtocol.self]
    let session = URLSession(configuration: configuration)
    defer { session.invalidateAndCancel(); CancelQueueProtocol.handler = nil }

    nonisolated(unsafe) var state = "running"
    nonisolated(unsafe) var deletes: [String] = []
    nonisolated(unsafe) var posts = 0
    CancelQueueProtocol.handler = { request in
        switch request.url!.path {
        case "/health":
            return (200, ["service": "transiroyt", "version": "0.5.0", "instance_id": "cancel", "data_id": ServerHealth.dataID(for: data)])
        case "/api/status":
            return (200, ["ready": true, "problems": []])
        default:
            if request.httpMethod == "DELETE" {
                deletes.append(request.url!.path)
                state = "cancelled"
                return (200, ["job": ["id": "job-active", "state": state, "stage": "translation", "fraction": 0.2, "message": "中止しました", "video": "input", "subtitles": "", "output": "output"]])
            }
            if request.httpMethod == "POST" {
                posts += 1
            }
            return (200, ["job": ["id": "job-active", "state": state, "stage": "translation", "fraction": 0.2, "message": "中止しました", "video": "input", "subtitles": "", "output": "output"], "models": ["llama_server": true, "gemma": true, "speaker_model": true, "separation_model": true, "indextts_model": true]])
        }
    }

    let store = BackendStore(session: session)
    store.projectURL = root
    await store.refresh()
    let queued = FileDubbingRequest(output: "next.mp4", originalVolume: 0, dubVolume: 1, allowDownload: true, overwrite: false)
    store.enqueueDubbing(queued, title: "queued")
    #expect(store.fileDubbing?.job?.running == true)

    await store.cancelFileDubbing("job-active")
    #expect(deletes == ["/api/file-dubbing/job-active"])
    #expect(store.cancellingJobID == nil)
    #expect(store.fileDubbing?.job?.state == "cancelled")
    #expect(store.errorMessage == nil)
    // User cancellation must not automatically kick off the next queued job.
    #expect(posts == 0)
    #expect(store.dubbingQueue.map(\.title) == ["queued"])
}
