# Windows版（開発プレビュー）

Windows 11 x64用のデスクトップ画面と推論経路。macOS版とファイル吹き替えの処理を共有する。
GUIはTkのWindows標準テーマを使い、ファイル選択・保存先選択はネイティブダイアログで開く。
利用者データは `%LOCALAPPDATA%\TransiroYT` に保存する。アプリの更新でこのフォルダを削除しない。
APIキーはWindows資格情報マネージャーへ保存する。

## 機能

- 動画＋任意のSRT、またはYouTube URLから日本語吹き替えを開始・中止する。
- 元言語・話者数・音量・保存先・モデル取得の許可を指定する。
- 進捗・結果・ライブラリ、翻訳用AIサービスの設定を表示する。
- IrodoriをPyTorch、WhisperをPyTorch、Kim Mel-Band RoFormerをMIT実装から移植したPyTorch版で実行する。
- 話者照合は既存のECAPAを使い、参照不足や生成失敗を別話者の声で補わない。

WindowsではCore ML、MLX、macOS音声認識を使わない。字幕のない入力はWhisperで字幕を作る。
Apple端末との連携・Sparkle自動更新はWindows版の提供対象外。
CPU実行に対応し、対応するPyTorchとドライバーがある場合はCUDAを利用できる。
速度・必要メモリ・GPUごとの動作はWindows実機で未測定。

## Windows上でビルドする

ビルド用PCにはGit、[uv](https://docs.astral.sh/uv/guides/install-python/)、
RustのMSVCツールチェーンとVisual Studio Build Toolsが必要。
利用者用フォルダにはPythonを同梱するため、完成後の起動にuvやRustは使わない。
初回の推論にはモデル取得用の通信と数十GB程度の空き容量を見込む。

1. ネイティブツールのフォルダを用意する。`ffmpeg.exe`、`ffprobe.exe`、`node.exe`、
   現行GGUFに対応する `llama-server.exe` と必要なDLLを入れる。
   FFmpegはGPL/nonfree無効のビルドを使う。`licenses/` と、配布元・対応ソース・
   固定版・再ビルド手順を記した `REBUILDING.md` も必要。
2. 開発リポジトリのルートで実行する。出力先は新規フォルダを指定する。

```powershell
uv run python scripts/build_windows.py `
  --output .local/work/windows-port/TransiroYT `
  --tools-dir C:\TransiroYT-build-tools
```

3. 完成したフォルダの `TransiroYT.exe` を起動する（`windows\TransiroYT.cmd` も利用可能）。
   フォルダ全体を移動する場合は、Python・DLL・第三者ソース・ライセンスも一緒に移動する。

ビルダーはAPI・音声処理・IndexTTSのPythonを分け、上流ソースを固定コミットで取得する。
モデルは同梱せず、実行時に取得する。`distribution/windows-*-packages.txt` に実際の依存一覧を残す。
Pythonの小バージョンと一部の推移依存はビルド時に解決するため、完全な再現ビルドではない。
完成フォルダは**未署名の開発プレビュー**。正式なWindows配布物を公開する前に、Windows側の
ライセンス一覧・ネイティブDLL・対応ソースの監査、署名、クリーンなWindowsでのインストール検証が必要。

ビルドの最後に、同梱API・推論モジュールの読み込み、Tkウインドウの作成、
同梱ツールの起動と、製品の合成処理を使った奇数サイズの合成映像→H.264/AAC→
全編デコードを検査する。結果は出力先と同階層の `*-verification/result.json` に残す。
これは実動画の吹き替え・声の品質・Windows標準プレーヤーの検証ではない。
Irodoriの同梱ソースには、SilentCipherを取得・適用しないための明示的なパッチを当て、
変更内容を同梱ソースの `TRANSIROYT-WINDOWS-CHANGES.txt` に記録する。

## 検証と制限

開発リポジトリの `.github/workflows/windows.yml` はWindows上で専用テストと静的検査を実行する定義（公開ソースには含めない）。
ワークフローの追加だけで、CI成功や実機動作の確認を済ませたという意味ではない。
モデル推論は重量級のため通常のユニットテストから分離する。

開発時の共通検査:

```powershell
uv run pytest -q
uv run ruff check backend scripts tests windows
git diff --check
```

Windows実機では、空のデータ領域からモデル取得、動画＋SRT、字幕なし動画、URL入力、
中止と再起動、日本語・空白を含むパス、Credential Managerへのキー保存・削除を確認する。
完成動画は同梱ffprobeで映像・音声トラックを検査し、同梱FFmpegで全編をデコードする。
Windows標準プレーヤーで再生し、本人の声・背景音・同期を聴感評価する。
このMacでのテスト結果を、これらのWindows検証の代わりにはしない。
