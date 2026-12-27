import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct FileDubbingView: View {
    @ObservedObject var store: BackendStore
    var preferencesRevision = 0
    @State private var youtubeURL = ""
    @State private var quickURL = ""
    @State private var youtubeQuality = "best"
    @State private var outputKind = DubbingOutput.dub
    @State private var video: URL?
    @State private var subtitles: URL?
    @State private var useFile = false
    @State private var submitting = false
    @State private var queueExpanded = true
    @State private var dropTarget = false
    @State private var queueDropTarget = false
    private var job: FileDubbingJob? { store.fileDubbing?.job }
    private var running: Bool { job?.running == true }
    private var idleURLs: [String] { Self.parseURLTokens(youtubeURL) }
    private var quickURLs: [String] { Self.parseURLTokens(quickURL) }
    private var inputReady: Bool { useFile ? video != nil : !idleURLs.isEmpty }

    var body: some View {
        Group {
            if let job, running {
                ScrollView {
                    VStack(alignment: .leading, spacing: 28) {
                        DubbingProgressView(store: store, job: job) { Task { await store.cancelFileDubbing(job.id) } }
                    }
                    .frame(maxWidth: 860)
                    .padding(.horizontal, 44)
                    .padding(.top, 36)
                    .padding(.bottom, 28)
                    .frame(maxWidth: .infinity)
                }
                .dropDestination(for: URL.self) { urls, _ in
                    enqueueDroppedFiles(urls)
                } isTargeted: { queueDropTarget = $0 }
                .safeAreaInset(edge: .bottom, spacing: 0) {
                    queueDock
                }
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: 28) {
                        input
                        if !store.dubbingQueue.isEmpty {
                            pausedQueueSection
                        }
                        if let job { completed(job) }
                    }
                    .frame(maxWidth: 860)
                    .padding(.horizontal, 44)
                    .padding(.top, 72)
                    .padding(.bottom, 40)
                    .frame(maxWidth: .infinity)
                }
            }
        }
        .task(id: preferencesRevision) {
            do {
                let preferences = try ProductPreferences.load()
                youtubeQuality = preferences.youtubeQuality
                outputKind = preferences.output
            } catch { store.errorMessage = error.localizedDescription }
        }
    }

    private var queueDock: some View {
        VStack(spacing: 0) {
            Divider()
            VStack(alignment: .leading, spacing: 10) {
                if !store.dubbingQueue.isEmpty {
                    HStack(spacing: 8) {
                        Button {
                            withAnimation(.easeInOut(duration: 0.16)) { queueExpanded.toggle() }
                        } label: {
                            HStack(spacing: 6) {
                                Image(systemName: queueExpanded ? "chevron.down" : "chevron.right")
                                    .font(.system(size: 11, weight: .semibold))
                                    .foregroundStyle(.secondary)
                                Text("待機中（\(store.dubbingQueue.count)件）")
                                    .font(.system(size: 12, weight: .semibold))
                                Text("・現在の処理が終わると順に開始")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                        }
                        .buttonStyle(.plain)
                        Spacer()
                        Button("すべて削除") { store.clearDubbingQueue() }
                            .buttonStyle(.plain)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    if queueExpanded {
                        ScrollView {
                            queueRows
                        }
                        .frame(maxHeight: 150)
                    }
                    Divider()
                }
                HStack(spacing: 10) {
                    HStack(spacing: 8) {
                        Image(systemName: "link")
                            .font(.system(size: 13))
                            .foregroundStyle(.secondary)
                        TextField("動画URLを追加", text: $quickURL, prompt: Text("動画URLを貼り付けてキューに追加（複数可）"))
                            .textFieldStyle(.plain)
                            .font(.system(size: 13))
                            .onSubmit { enqueueQuickURLs() }
                            .accessibilityLabel("キューに追加する動画URL")
                        if !quickURL.isEmpty {
                            Button { quickURL = "" } label: { Image(systemName: "xmark.circle.fill") }
                                .buttonStyle(.plain)
                                .foregroundStyle(.tertiary)
                                .accessibilityLabel("追加URLを消去")
                        }
                    }
                    .padding(.horizontal, 12)
                    .frame(height: 34)
                    .background(Color.primary.opacity(0.05), in: RoundedRectangle(cornerRadius: 8))
                    .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(Color.primary.opacity(0.12)))

                    qualityPicker(compact: true)
                    outputPicker(compact: true)

                    Button("ファイル…", systemImage: "film.stack") { selectFilesForQueue() }
                        .controlSize(.regular)
                        .disabled(!store.canStartFileDubbing)

                    Button(action: enqueueQuickURLs) {
                        Label(quickURLs.count > 1 ? "\(quickURLs.count)件追加" : "キューに追加", systemImage: "plus")
                            .fontWeight(.semibold)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.yellow)
                    .controlSize(.regular)
                    .disabled(quickURLs.isEmpty || !store.canStartFileDubbing)
                }
                HStack(spacing: 6) {
                    Image(systemName: queueDropTarget ? "arrow.down.circle.fill" : "tray.and.arrow.down")
                        .font(.system(size: 11))
                        .foregroundStyle(queueDropTarget ? Color.yellow : .secondary)
                    Text(queueDropTarget
                         ? "ドロップするとキューの末尾に追加されます"
                         : quickURLs.count > 1
                             ? "Enterまたは「\(quickURLs.count)件追加」でまとめてキューに追加します"
                             : "複数URLの貼り付けや動画ファイルのドラッグ＆ドロップにも対応しています")
                        .font(.caption)
                        .foregroundStyle(queueDropTarget ? Color.primary : .secondary)
                }
            }
            .frame(maxWidth: 860)
            .padding(.horizontal, 44)
            .padding(.vertical, 14)
            .frame(maxWidth: .infinity)
        }
        .background(.bar)
        .overlay(
            RoundedRectangle(cornerRadius: 2)
                .strokeBorder(queueDropTarget ? Color.yellow : Color.clear, lineWidth: 2)
        )
        .dropDestination(for: URL.self) { urls, _ in
            enqueueDroppedFiles(urls)
        } isTargeted: { queueDropTarget = $0 }
    }

    private var pausedQueueSection: some View {
        GroupBox {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("待機中（\(store.dubbingQueue.count)件）").font(.headline)
                        Text("追加した順に処理します。失敗・中止すると停止します。アプリを終了すると待機中の項目は解除されます。")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button("すべて削除") { store.clearDubbingQueue() }
                        .buttonStyle(.plain)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                queueRows
                HStack {
                    Spacer()
                    Button("次の動画を開始") { Task { await store.startNextDubbing() } }
                        .buttonStyle(.borderedProminent)
                        .tint(.yellow)
                        .disabled(!store.canStartFileDubbing || store.submittingDubbing)
                }
            }
            .padding(8)
        }
    }

    private var queueRows: some View {
        VStack(spacing: 6) {
            ForEach(Array(store.dubbingQueue.enumerated()), id: \.element.id) { index, item in
                HStack(spacing: 10) {
                    Text("\(index + 1)")
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .frame(width: 20, alignment: .trailing)
                    Image(systemName: item.request.youtubeUrl != nil ? "link" : "film")
                        .font(.system(size: 12))
                        .foregroundStyle(.secondary)
                        .frame(width: 14)
                    Text(item.title)
                        .font(.system(size: 13))
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .textSelection(.enabled)
                        .help(item.title)
                    Spacer(minLength: 8)
                    if let quality = item.request.youtubeQuality, quality != "best" {
                        queueTag("\(quality)p")
                    }
                    if item.request.subtitles != nil {
                        queueTag("SRT付き")
                    }
                    if let kind = item.request.outputKind, kind != .dub {
                        queueTag(kind.shortLabel)
                    }
                    HStack(spacing: 2) {
                        Button {
                            store.moveQueuedDubbing(from: index, direction: -1)
                        } label: {
                            Image(systemName: "arrow.up")
                                .font(.system(size: 11))
                                .frame(width: 22, height: 22)
                        }
                        .buttonStyle(.plain)
                        .foregroundStyle(index == 0 ? .quaternary : .secondary)
                        .disabled(index == 0)
                        .accessibilityLabel("上へ移動")

                        Button {
                            store.moveQueuedDubbing(from: index, direction: 1)
                        } label: {
                            Image(systemName: "arrow.down")
                                .font(.system(size: 11))
                                .frame(width: 22, height: 22)
                        }
                        .buttonStyle(.plain)
                        .foregroundStyle(index == store.dubbingQueue.count - 1 ? .quaternary : .secondary)
                        .disabled(index == store.dubbingQueue.count - 1)
                        .accessibilityLabel("下へ移動")

                        Button {
                            store.removeQueuedDubbing(item.id)
                        } label: {
                            Image(systemName: "xmark")
                                .font(.system(size: 11))
                                .frame(width: 22, height: 22)
                        }
                        .buttonStyle(.plain)
                        .foregroundStyle(.secondary)
                        .accessibilityLabel("削除")
                    }
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 8))
            }
        }
    }

    private func queueTag(_ label: String) -> some View {
        Text(label)
            .font(.system(size: 10, weight: .medium))
            .foregroundStyle(.secondary)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(Color.primary.opacity(0.06), in: Capsule())
    }

    private var input: some View {
        VStack(alignment: .leading, spacing: 32) {
            Text(outputKind.dub ? "日本語吹き替え" : "日本語字幕")
                .font(.system(size: 40, weight: .semibold, design: .default)).tracking(-1.5)
                .padding(.bottom, 10)
            HStack(spacing: 24) {
                sourceButton("URL", symbol: "link", file: false)
                sourceButton("ファイル", symbol: "film", file: true)
            }
            if useFile {
                VStack(spacing: 20) {
                    HStack(spacing: 20) {
                        Image(systemName: video == nil ? "arrow.down.document" : "film")
                            .font(.system(size: 30, weight: .ultraLight)).foregroundStyle(.secondary)
                        VStack(alignment: .leading, spacing: 8) {
                            Text(video?.lastPathComponent ?? "動画をドロップ（複数選択可）")
                                .font(.system(size: 18, weight: .medium)).lineLimit(2).truncationMode(.middle)
                            Button(video == nil ? "ファイルを選択" : "変更") { selectVideo() }.buttonStyle(.link)
                        }
                        Spacer()
                    }.padding(28)
                        .frame(maxWidth: .infinity, minHeight: 130, alignment: .leading)
                        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))
                        .overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(dropTarget ? Color.yellow : Color.primary.opacity(0.1), style: StrokeStyle(lineWidth: 1, dash: [5, 5])))
                        .dropDestination(for: URL.self) { urls, _ in
                            handleIdleDroppedFiles(urls)
                        } isTargeted: { dropTarget = $0 }
                    HStack {
                        if let subtitles {
                            Label(subtitles.lastPathComponent, systemImage: "captions.bubble").lineLimit(1)
                            Button { self.subtitles = nil } label: { Image(systemName: "xmark") }
                                .buttonStyle(.plain).accessibilityLabel("外部字幕を解除")
                        } else {
                            VStack(alignment: .leading, spacing: 4) {
                                Button("SRTを追加", systemImage: "plus") { selectSubtitles() }.buttonStyle(.link)
                                Text("SRTも動画内の字幕もない場合は、音声から字幕を作成します。")
                                    .font(.caption).foregroundStyle(.tertiary)
                            }
                        }
                        Spacer()
                        startButton
                    }.font(.callout).foregroundStyle(.secondary)
                }
            } else {
                VStack(alignment: .leading, spacing: 16) {
                    HStack(spacing: 16) {
                        HStack(spacing: 14) {
                            Image(systemName: "link").font(.system(size: 18, weight: .light)).foregroundStyle(.secondary)
                            TextField("動画URL", text: $youtubeURL, prompt: Text("YouTube・BilibiliのURLを貼り付け"))
                                .textFieldStyle(.plain).font(.system(size: 18)).onSubmit { start() }
                                .accessibilityLabel("動画URL")
                            if !youtubeURL.isEmpty {
                                Button { youtubeURL = "" } label: { Image(systemName: "xmark.circle.fill") }
                                    .buttonStyle(.plain).foregroundStyle(.tertiary).accessibilityLabel("URLを消去")
                            }
                        }.padding(.horizontal, 20).frame(height: 62)
                            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
                            .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(Color.primary.opacity(0.12)))
                        startButton
                    }
                    VStack(alignment: .leading, spacing: 6) {
                        qualityPicker(compact: false)
                        Text(youtubeQuality == "best" ? "動画で利用できる最高画質を取得します。" : "指定した画質以下で、利用できる最高画質を取得します。")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
            }
            VStack(alignment: .leading, spacing: 6) {
                outputPicker(compact: false)
                Text(outputKind.detail).font(.caption).foregroundStyle(.secondary)
            }
            if !store.connected {
                Label(store.starting ? "接続中" : "未接続", systemImage: "circle.dotted")
                    .font(.caption).foregroundStyle(.tertiary)
            }
            Text("モデルは初回に自動取得します（約21 GB）。")
                .font(.caption).foregroundStyle(.secondary)
            Button("初回の準備と利用条件") { store.showGuide = true }
                .buttonStyle(.link).font(.caption)
            if store.installation?.isOnDiskImage == true {
                Text("アプリを「アプリケーション」フォルダへ移してから開いてください。")
                    .font(.callout).foregroundStyle(.secondary)
            }
        }
    }

    @ViewBuilder
    private func qualityPicker(compact: Bool) -> some View {
        let picker = Picker("ダウンロード画質", selection: Binding(get: { youtubeQuality }, set: { quality in
            do {
                var preferences = try ProductPreferences.load()
                preferences.youtubeQuality = quality
                try preferences.save()
                youtubeQuality = quality
            } catch { store.errorMessage = error.localizedDescription }
        })) {
            Text(compact ? "自動" : "最高画質（自動）").tag("best")
            Text(compact ? "2160p" : "2160p（4K）").tag("2160")
            Text("1440p").tag("1440")
            Text("1080p").tag("1080")
            Text("720p").tag("720")
            Text("480p").tag("480")
            Text("360p").tag("360")
        }
        .pickerStyle(.menu)
        .fixedSize()
        .font(compact ? .caption : .callout)
        .accessibilityLabel("ダウンロード画質")
        if compact {
            picker.labelsHidden()
        } else {
            picker
        }
    }

    @ViewBuilder
    private func outputPicker(compact: Bool) -> some View {
        let picker = Picker("作成するもの", selection: Binding(get: { outputKind }, set: { kind in
            do {
                var preferences = try ProductPreferences.load()
                preferences.output = kind
                try preferences.save()
                outputKind = kind
            } catch { store.errorMessage = error.localizedDescription }
        })) {
            ForEach(DubbingOutput.allCases) { kind in
                Text(compact ? kind.shortLabel : kind.label).tag(kind)
            }
        }
        .pickerStyle(.menu)
        .fixedSize()
        .font(compact ? .caption : .callout)
        .accessibilityLabel("作成するもの")
        if compact {
            picker.labelsHidden().help("キューに追加する項目で作成するもの")
        } else {
            picker
        }
    }

    private var startButton: some View {
        Button(action: start) {
            HStack(spacing: 10) {
                if submitting { ProgressView().controlSize(.small) }
                else { Image(systemName: "arrow.right") }
                Text(submitting ? "開始中" : !store.dubbingQueue.isEmpty ? "追加" : "開始").fontWeight(.semibold)
            }.font(.system(size: 16)).frame(width: 104, height: 44)
        }.buttonStyle(.borderedProminent).tint(.yellow).controlSize(.large)
            .disabled(!inputReady || submitting || store.submittingDubbing || !store.canStartFileDubbing).keyboardShortcut(.defaultAction)
    }

    private func sourceButton(_ title: String, symbol: String, file: Bool) -> some View {
        Button { useFile = file } label: {
            HStack(spacing: 8) {
                Image(systemName: symbol).font(.system(size: 13))
                Text(title).font(.system(size: 14, weight: .medium))
            }.foregroundStyle(useFile == file ? Color.primary : .secondary)
                .padding(.bottom, 10)
                .overlay(alignment: .bottom) {
                    if useFile == file { Capsule().fill(Color.yellow).frame(height: 2) }
                }
        }.buttonStyle(.plain)
    }

    @ViewBuilder private func completed(_ job: FileDubbingJob) -> some View {
        VStack(alignment: .leading, spacing: 16) {
            Divider()
            Label(job.state == "done" ? "完了" : job.state == "error" ? "作成失敗" : "中止", systemImage: job.state == "done" ? "checkmark.circle" : "exclamationmark.circle")
                .font(.title2.weight(.semibold))
            if job.state == "done" {
                let output = URL(fileURLWithPath: job.output)
                let files = [output] + (job.subtitleFile.map { [URL(fileURLWithPath: $0)] } ?? [])
                ForEach(files, id: \.self) { Text($0.lastPathComponent).foregroundStyle(.secondary) }
                if let summary = job.summary {
                    HStack(spacing: 24) {
                        if job.subtitlesOnly {
                            Text("字幕 \(summary.ready)区間")
                            if summary.skipped > 0 { Text("翻訳できなかった区間 \(summary.skipped)") }
                        } else {
                            Text("吹き替え \(summary.ready)区間")
                            if summary.skipped > 0 { Text("元音声 \(summary.skipped)区間") }
                        }
                    }.font(.callout).monospacedDigit()
                }
                HStack {
                    if output.pathExtension.lowercased() == "mp4" {
                        Button("再生", systemImage: "play.fill") { NSWorkspace.shared.open(output) }
                    }
                    Button("Finderで表示", systemImage: "folder") { NSWorkspace.shared.activateFileViewerSelecting(files) }
                }
            } else if let error = job.error { Text(error).textSelection(.enabled).foregroundStyle(.secondary) }
        }
    }

    private func selectVideo() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = [.movie, UTType(filenameExtension: "mkv") ?? .data]
        if panel.runModal() == .OK {
            _ = handleIdleDroppedFiles(panel.urls)
        }
    }

    private func selectFilesForQueue() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = [.movie, UTType(filenameExtension: "mkv") ?? .data, UTType(filenameExtension: "srt") ?? .plainText]
        if panel.runModal() == .OK {
            _ = enqueueDroppedFiles(panel.urls)
        }
    }

    private func selectSubtitles() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [UTType(filenameExtension: "srt") ?? .plainText]
        if panel.runModal() == .OK { subtitles = panel.url }
    }

    static func parseURLTokens(_ raw: String) -> [String] {
        raw.matches(of: #/https?://[^\s<>【】]+/#.ignoresCase()).map { String($0.output) }
    }

    private func isSubtitleFile(_ url: URL) -> Bool {
        url.pathExtension.lowercased() == "srt"
    }

    private func isVideoFile(_ url: URL) -> Bool {
        guard url.isFileURL, !isSubtitleFile(url) else { return false }
        let ext = url.pathExtension.lowercased()
        if ["mp4", "mov", "m4v", "mkv", "webm", "avi"].contains(ext) { return true }
        return UTType(filenameExtension: ext)?.conforms(to: .movie) == true
    }

    private func pairVideosAndSubtitles(_ urls: [URL]) -> [(video: URL, subtitles: URL?)] {
        let files = urls.filter(\.isFileURL)
        let videos = files.filter(isVideoFile)
        let srts = files.filter(isSubtitleFile)
        if videos.count == 1 && srts.count == 1 {
            return [(videos[0], srts[0])]
        }
        var srtByStem: [String: URL] = [:]
        for srt in srts {
            srtByStem[srt.deletingPathExtension().lastPathComponent] = srt
        }
        return videos.map { videoURL in
            (videoURL, srtByStem[videoURL.deletingPathExtension().lastPathComponent])
        }
    }

    private func buildRequest(youtubeURL: String?, video: URL?, subtitles: URL?, preferences: ProductPreferences) throws -> (FileDubbingRequest, String) {
        let directory = URL(fileURLWithPath: (preferences.outputDirectory as NSString).expandingTildeInPath, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let isFile = video != nil
        let name = isFile ? video!.deletingPathExtension().lastPathComponent : "Video"
        let kind = preferences.output
        let output = directory.appendingPathComponent("\(name)-\(UUID().uuidString.prefix(8)).ja.\(kind.fileExtension)")
        let request = FileDubbingRequest(
            video: isFile ? video?.path : nil,
            subtitles: isFile ? subtitles?.path : nil,
            output: output.path,
            originalVolume: preferences.originalVolume,
            dubVolume: preferences.dubVolume,
            speakers: preferences.speakers,
            steps: preferences.synthesisSteps,
            allowDownload: true,
            overwrite: false,
            youtubeUrl: isFile ? nil : youtubeURL,
            youtubeQuality: isFile ? nil : preferences.youtubeQuality,
            dub: kind.dub,
            japaneseSubtitles: kind.japaneseSubtitles
        )
        let title = isFile ? video!.lastPathComponent : (youtubeURL ?? name)
        return (request, title)
    }

    private func enqueueQuickURLs() {
        let urls = quickURLs
        guard !urls.isEmpty, store.canStartFileDubbing else { return }
        do {
            let preferences = try ProductPreferences.load()
            for url in urls {
                let (request, title) = try buildRequest(youtubeURL: url, video: nil, subtitles: nil, preferences: preferences)
                store.enqueueDubbing(request, title: title)
            }
            quickURL = ""
        } catch { store.errorMessage = error.localizedDescription }
    }

    @discardableResult
    private func enqueueDroppedFiles(_ urls: [URL]) -> Bool {
        let pairs = pairVideosAndSubtitles(urls)
        guard !pairs.isEmpty else { return false }
        do {
            let preferences = try ProductPreferences.load()
            for pair in pairs {
                let (request, title) = try buildRequest(youtubeURL: nil, video: pair.video, subtitles: pair.subtitles, preferences: preferences)
                store.enqueueDubbing(request, title: title)
            }
            return true
        } catch {
            store.errorMessage = error.localizedDescription
            return false
        }
    }

    @discardableResult
    private func handleIdleDroppedFiles(_ urls: [URL]) -> Bool {
        let files = urls.filter(\.isFileURL)
        let srts = files.filter(isSubtitleFile)
        let videos = files.filter(isVideoFile)
        if videos.isEmpty && !srts.isEmpty {
            subtitles = srts[0]
            useFile = true
            return true
        }
        let pairs = pairVideosAndSubtitles(files)
        guard let first = pairs.first else { return false }
        video = first.video
        if let firstSub = first.subtitles {
            subtitles = firstSub
        }
        useFile = true
        if pairs.count > 1 {
            do {
                let preferences = try ProductPreferences.load()
                for extra in pairs.dropFirst() {
                    let (request, title) = try buildRequest(youtubeURL: nil, video: extra.video, subtitles: extra.subtitles, preferences: preferences)
                    store.enqueueDubbing(request, title: title)
                }
            } catch { store.errorMessage = error.localizedDescription }
        }
        return true
    }

    private func start() {
        guard inputReady, !submitting, !store.submittingDubbing, store.canStartFileDubbing else { return }
        do {
            let preferences = try ProductPreferences.load()
            if useFile {
                let (request, title) = try buildRequest(youtubeURL: nil, video: video, subtitles: subtitles, preferences: preferences)
                if running || !store.dubbingQueue.isEmpty {
                    store.enqueueDubbing(request, title: title)
                    video = nil
                    subtitles = nil
                } else {
                    submitting = true
                    Task {
                        if await store.startFileDubbing(request) {
                            video = nil
                            subtitles = nil
                        }
                        submitting = false
                    }
                }
            } else {
                let urls = idleURLs
                guard !urls.isEmpty else { return }
                let items = try urls.map { try buildRequest(youtubeURL: $0, video: nil, subtitles: nil, preferences: preferences) }
                if running || !store.dubbingQueue.isEmpty {
                    for (request, title) in items {
                        store.enqueueDubbing(request, title: title)
                    }
                    youtubeURL = ""
                } else {
                    submitting = true
                    Task {
                        if await store.startFileDubbing(items[0].0) {
                            for (request, title) in items.dropFirst() {
                                store.enqueueDubbing(request, title: title)
                            }
                            youtubeURL = ""
                        }
                        submitting = false
                    }
                }
            }
        } catch { store.errorMessage = error.localizedDescription }
    }
}
