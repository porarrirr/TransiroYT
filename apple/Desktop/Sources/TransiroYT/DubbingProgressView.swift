import SwiftUI

struct DubbingProgressView: View {
    @ObservedObject var store: BackendStore
    @State private var workers: MobileWorkersStatus?
    @State private var workersUnavailable = false
    let job: FileDubbingJob
    let cancel: () -> Void
    private var stages: [(String, String)] {
        job.subtitlesOnly
            ? [("取得", "arrow.down"), ("字幕の準備", "captions.bubble"), ("翻訳", "character.book.closed"), ("字幕の書き出し", "doc.text")]
            : [("取得", "arrow.down"), ("音声の分析", "waveform.path"), ("話者の判定", "person.wave.2"), ("翻訳・音声生成", "waveform"), ("動画の書き出し", "film.stack")]
    }
    private var current: Int {
        if job.subtitlesOnly {
            return switch job.stage {
            case "download", "model_download": 0
            case "prepare": 1
            case "translation": 2
            default: 3
            }
        }
        return switch job.stage {
        case "download", "model_download": 0
        case "prepare": 1
        case "speakers", "reference_conversion": 2
        case "translation", "synthesis": 3
        default: 4
        }
    }
    // The dub's translation and synthesis share one step, shown with the synthesis progress.
    private var synthesisStep: Bool { !job.subtitlesOnly && current == 3 }
    private var progress: Double? {
        if job.stage == "download" { return job.downloads?["youtube"]?.fraction }
        if synthesisStep { return job.activities?["synthesis"]?.fraction }
        if job.stage == "model_download" || job.stage == "mix" { return nil }
        return job.fraction
    }
    private var activeModel: String? {
        if synthesisStep, let synthesis = job.activities?["synthesis"] {
            return synthesis.model ?? job.model
        }
        return job.activities?[job.stage]?.model ?? job.model
    }

    private var cancelling: Bool { store.cancellingJobID == job.id }

    var body: some View {
        VStack(alignment: .leading, spacing: 30) {
            header
            stageOverview
            activityProgress
            if !job.subtitlesOnly { workerProgress }
            downloadProgress
            Divider()
            HStack {
                Image(systemName: "film").font(.system(size: 12)).foregroundStyle(.tertiary)
                Text(URL(fileURLWithPath: job.output).lastPathComponent).font(.system(size: 11)).foregroundStyle(.tertiary).lineLimit(1)
                Spacer()
                cancelButton(controlSize: .small)
            }
        }
        .task {
            while !Task.isCancelled {
                do {
                    workers = try await store.request("/api/mobile")
                    workersUnavailable = false
                } catch { workersUnavailable = true }
                do { try await Task.sleep(for: .seconds(2)) } catch { break }
            }
        }
    }

    private var header: some View {
        HStack(spacing: 12) {
            HStack(spacing: 8) {
                Circle().fill(Color.yellow).frame(width: 5, height: 5)
                Text(cancelling ? "作業を中断しています…" : (job.subtitlesOnly ? "日本語字幕を作成中" : "吹き替えを作成中"))
                    .font(.system(size: 12, weight: .medium))
            }.foregroundStyle(.secondary)
            Spacer()
            if let started = job.startedAt {
                TimelineView(.periodic(from: .now, by: 1)) { context in
                    let seconds = max(0, Int(context.date.timeIntervalSince1970 - started))
                    Text(String(format: "%02d:%02d", seconds / 60, seconds % 60))
                        .monospacedDigit().font(.system(size: 12, design: .monospaced)).foregroundStyle(.secondary)
                }
            }
            cancelButton(controlSize: .regular)
        }
    }

    private func cancelButton(controlSize: ControlSize) -> some View {
        Button(role: .destructive, action: cancel) {
            HStack(spacing: 6) {
                if cancelling {
                    ProgressView().controlSize(.small)
                } else {
                    Image(systemName: "stop.fill").font(.system(size: 10))
                }
                Text(cancelling ? "中断中…" : "作業を中断")
                    .fontWeight(.medium)
            }
        }
        .buttonStyle(.bordered)
        .controlSize(controlSize)
        .disabled(cancelling)
        .help("実行中の作業を中断します")
    }

    private var stageOverview: some View {
        HStack(alignment: .top, spacing: 44) {
            VStack(alignment: .leading, spacing: 24) {
                VStack(alignment: .leading, spacing: 10) {
                    Text("\(String(format: "%02d", current + 1)) / \(String(format: "%02d", stages.count))")
                        .font(.system(size: 12, weight: .medium, design: .monospaced)).foregroundStyle(.secondary)
                    Text(stages[current].0).font(.system(size: 28, weight: .semibold)).tracking(-1)
                }
                HStack(spacing: 8) {
                    Text(synthesisStep ? "音声生成の進捗" : "現在の工程の進捗").font(.caption).foregroundStyle(.secondary)
                    if let activeModel, !activeModel.isEmpty {
                        modelBadge(activeModel)
                    }
                }
                HStack(alignment: .firstTextBaseline, spacing: 4) {
                    if let progress {
                        Text("\(Int(progress * 100))").font(.system(size: 76, weight: .ultraLight, design: .rounded))
                        Text("%").font(.system(size: 22, weight: .light)).foregroundStyle(.secondary)
                    } else {
                        Text("処理中").font(.system(size: 42, weight: .ultraLight))
                    }
                }.monospacedDigit().frame(height: 88, alignment: .bottomLeading)
                VStack(alignment: .leading, spacing: 16) {
                    ProgressView(value: progress).progressViewStyle(DubbingBarStyle())
                    Text(job.message).font(.system(size: 12)).foregroundStyle(.secondary)
                        .lineSpacing(4).textSelection(.enabled).frame(minHeight: 36, alignment: .topLeading)
                }
            }.frame(maxWidth: .infinity, alignment: .leading)
            VStack(alignment: .leading, spacing: 0) {
                ForEach(stages.indices, id: \.self) { index in
                    let parallel = index == 2 && synthesisStep && (job.activities?["speakers"]?.fraction ?? 1) < 1
                    let active = index == current || parallel
                    HStack(alignment: .top, spacing: 14) {
                        VStack(spacing: 6) {
                            ZStack {
                                Circle().strokeBorder(active ? Color.yellow : Color.primary.opacity(0.15), lineWidth: 1).frame(width: 24, height: 24)
                                if index < current && !parallel {
                                    Image(systemName: "checkmark").font(.system(size: 9, weight: .medium)).foregroundStyle(.secondary)
                                } else if active {
                                    Circle().fill(Color.yellow).frame(width: 5, height: 5)
                                }
                            }
                            if index < stages.count - 1 {
                                Rectangle().fill(Color.primary.opacity(0.09)).frame(width: 1, height: 28)
                            }
                        }
                        VStack(alignment: .leading, spacing: 4) {
                            Text(stages[index].0).font(.system(size: 13, weight: active ? .semibold : .regular))
                                .foregroundStyle(active ? Color.primary : .secondary)
                            if active {
                                Text(parallel ? "並行処理中" : "処理中").font(.system(size: 10, weight: .medium)).foregroundStyle(.yellow)
                            }
                        }.padding(.top, 4)
                    }.frame(height: 64, alignment: .top)
                }
            }.frame(width: 192, alignment: .leading)
        }
    }

    private var activityProgress: some View {
        GroupBox("工程別の進み具合") {
            VStack(alignment: .leading, spacing: 16) {
                ForEach(job.subtitlesOnly ? [("translation", "翻訳")]
                        : [("speakers", "話者の判定"), ("reference_conversion", "参照音声の調整"), ("translation", "翻訳"), ("synthesis", "音声生成")], id: \.0) { stage, title in
                    let activity = job.activities?[stage]
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(spacing: 8) {
                            Text(title).font(.headline)
                            if let model = activity?.model, !model.isEmpty {
                                modelBadge(model)
                            }
                            Spacer()
                            if let activity {
                                Text(activity.fraction >= 1 ? "完了" : activity.fraction.formatted(.percent.precision(.fractionLength(0))))
                                    .monospacedDigit()
                            } else {
                                Text("待機中").foregroundStyle(.secondary)
                            }
                        }
                        ProgressView(value: activity?.fraction ?? 0).tint(.yellow)
                        if let activity {
                            Text(activity.message).font(.callout).foregroundStyle(.secondary).textSelection(.enabled)
                            if activity.fraction < 1 {
                                TimelineView(.periodic(from: .now, by: 1)) { context in
                                    let seconds = max(0, Int(context.date.timeIntervalSince1970 - activity.updatedAt))
                                    Text("進捗更新から\(seconds)秒")
                                        .font(.caption).foregroundStyle(.secondary).monospacedDigit()
                                }
                            }
                        }
                    }
                }
            }.padding(8)
        }
    }

    private func modelBadge(_ model: String) -> some View {
        Label(model, systemImage: "cpu")
            .font(.system(size: 11, weight: .medium))
            .foregroundStyle(.secondary)
            .lineLimit(1)
            .truncationMode(.tail)
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(Color.primary.opacity(0.06), in: Capsule())
            .overlay(Capsule().strokeBorder(Color.primary.opacity(0.1)))
    }

    @ViewBuilder private var workerProgress: some View {
        if let workers, !workers.devices.isEmpty {
            GroupBox {
                VStack(alignment: .leading, spacing: 12) {
                    Label("Macとモバイルの分担", systemImage: "iphone.and.ipad").font(.headline)
                    Text("Macが翻訳・音声生成を自動で割り振ります。完了件数は接続してからの累計です。")
                        .font(.caption).foregroundStyle(.secondary)
                    ForEach(workers.devices) { device in
                        HStack {
                            Image(systemName: device.online ? "iphone" : "wifi.slash")
                            VStack(alignment: .leading, spacing: 4) {
                                Text(device.name).font(.callout.weight(.medium))
                                Text(device.online ? device.displayState : "切断・Macで処理を続けます")
                                    .font(.caption).foregroundStyle(.secondary)
                            }
                            Spacer()
                            Text("完了 \(device.completed)件").monospacedDigit()
                        }
                    }
                    if workersUnavailable {
                        Text("端末の状態を更新できません。前回の情報を表示しています。")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }.padding(8)
            }
        } else if workersUnavailable {
            Text("モバイル連携の状態を取得できません。")
                .font(.caption).foregroundStyle(.secondary)
        }
    }

    @ViewBuilder private var downloadProgress: some View {
        if let downloads = job.downloads, !downloads.isEmpty {
            Divider()
            VStack(alignment: .leading, spacing: 14) {
                ForEach(downloads.sorted(by: { $0.key < $1.key }), id: \.key) { key, download in
                    HStack(spacing: 16) {
                        Image(systemName: ["complete", "ready"].contains(download.state) ? "checkmark" : "arrow.down").font(.system(size: 10)).foregroundStyle(.secondary).frame(width: 16)
                        Text(["coreml": "音声生成モデル（Irodori-TTS Core ML）", "gemma": "翻訳・言語モデル（Gemma 4 E4B）", "plamo": "翻訳モデル（PLaMo 2B）", "speaker_model": "話者照合モデル（ECAPA）", "diarization_model": "話者区間モデル（Nemotron）", "separation_model": "音源分離モデル（Kim Mel-Band RoFormer）", "speech_check_model": "音声確認モデル（Whisper large-v3-turbo）", "indextts_model": "参照音声モデル（IndexTTS-2.5）", "youtube": "動画・字幕"][key] ?? key)
                            .font(.system(size: 12)).foregroundStyle(.secondary)
                        Spacer()
                        if download.state != "downloading" {
                            Text(download.detail).font(.system(size: 11)).monospacedDigit().foregroundStyle(.secondary)
                        }
                    }
                    if download.state == "downloading" {
                        DownloadActivityView(downloaded: Double(download.downloaded), total: download.total.map(Double.init),
                                             speed: download.speed, eta: download.eta, updatedAt: download.updatedAt)
                            .id(job.id + key)
                    }
                    if !["complete", "ready", "downloading"].contains(download.state) {
                        ProgressView(value: download.state == "preparing" ? nil : download.fraction).progressViewStyle(DubbingBarStyle())
                    }
                }
            }
        }
    }
}

private struct DubbingBarStyle: ProgressViewStyle {
    @State private var moving = false
    func makeBody(configuration: Configuration) -> some View {
        GeometryReader { geometry in
            ZStack(alignment: .leading) {
                Capsule().fill(Color.primary.opacity(0.08))
                if let fraction = configuration.fractionCompleted {
                    Capsule().fill(Color.yellow.gradient).frame(width: geometry.size.width * fraction)
                } else {
                    Capsule().fill(Color.yellow.opacity(0.8)).frame(width: geometry.size.width * 0.2)
                        .offset(x: moving ? geometry.size.width * 0.8 : 0)
                        .animation(.easeInOut(duration: 1.8).repeatForever(autoreverses: true), value: moving)
                        .onAppear { moving = true }
                }
            }
        }.frame(height: 3)
    }
}
