"""Native Tk desktop controls; network and process work stay off the UI thread."""
from __future__ import annotations

import copy
import os
import queue
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .client import Backend, ServiceError


class Desktop:
    def __init__(self, window, backend):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.window, self.backend = window, backend
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='desktop-api')
        self.events = queue.Queue()
        self.closed = False
        self.ready = False
        self.polling = False
        self.job = None
        self.library_entries = []
        window.title('TransiroYT')
        window.geometry('850x740')
        window.minsize(700, 640)
        window.protocol('WM_DELETE_WINDOW', self.close)
        icon = backend.root / 'assets/AppIcon.png'
        if icon.is_file():
            self.icon = tk.PhotoImage(file=icon)
            window.iconphoto(True, self.icon)
        style = ttk.Style()
        if 'vista' in style.theme_names():
            style.theme_use('vista')
        style.configure('Accent.TButton', foreground='#806000')
        body = ttk.Frame(window, padding=18)
        body.pack(fill='both', expand=True)
        heading = ttk.Frame(body)
        heading.pack(fill='x')
        ttk.Label(heading, text='TransiroYT', font=('Segoe UI', 22, 'bold')).pack(side='left')
        ttk.Button(heading, text='設定', command=self.open_settings).pack(side='right')
        ttk.Label(body, text='動画を話者ごとの声で日本語に吹き替えます。').pack(anchor='w', pady=(4, 16))
        notebook = ttk.Notebook(body)
        notebook.pack(fill='both', expand=True)
        form = ttk.Frame(notebook, padding=14)
        library = ttk.Frame(notebook, padding=14)
        notebook.add(form, text='吹き替え')
        notebook.add(library, text='ライブラリ')
        form.columnconfigure(1, weight=1)
        self.source = tk.StringVar(value='file')
        source = ttk.Frame(form)
        source.grid(row=0, column=0, columnspan=3, sticky='w', pady=6)
        for text, value in [('動画ファイル', 'file'), ('YouTube URL', 'youtube')]:
            ttk.Radiobutton(source, text=text, variable=self.source, value=value).pack(side='left', padx=(0, 18))
        self.video = tk.StringVar()
        self.subtitles = tk.StringVar()
        self.youtube = tk.StringVar()
        self.output = tk.StringVar()
        for row, label, variable, picker in [
            (1, '動画', self.video, self.pick_video),
            (2, '字幕（省略可）', self.subtitles, self.pick_subtitles),
            (3, 'YouTube URL', self.youtube, None),
            (4, '保存先 MP4', self.output, self.pick_output),
        ]:
            ttk.Label(form, text=label).grid(row=row, column=0, sticky='w', pady=6, padx=(0, 10))
            ttk.Entry(form, textvariable=variable).grid(row=row, column=1, sticky='ew', pady=6)
            if picker:
                ttk.Button(form, text='選択…', command=picker).grid(row=row, column=2, padx=(8, 0))
        options = ttk.Frame(form)
        options.grid(row=5, column=0, columnspan=3, sticky='ew', pady=12)
        self.language = tk.StringVar(value='auto')
        self.speakers = tk.StringVar(value='')
        self.steps = tk.StringVar(value='10')
        self.original = tk.StringVar(value='0')
        self.volume = tk.StringVar(value='1')
        self.quality = tk.StringVar(value='best')
        for row, label, variable, choices in [
            (0, '元の言語', self.language, ['auto', 'en', 'zh', 'ko', 'es', 'fr', 'de', 'ja']),
            (1, '話者数（空欄で自動）', self.speakers, None),
            (2, '音声生成ステップ', self.steps, None),
            (3, '吹き替え中の元の声（0〜2）', self.original, None),
            (4, '吹き替え音量（0超〜2）', self.volume, None),
            (5, 'YouTube画質', self.quality, ['best', '2160', '1440', '1080', '720', '480', '360']),
        ]:
            ttk.Label(options, text=label).grid(row=row, column=0, sticky='w', pady=3, padx=(0, 12))
            field = (ttk.Combobox(options, textvariable=variable, values=choices, width=20)
                     if choices else ttk.Entry(options, textvariable=variable, width=23))
            field.grid(row=row, column=1, sticky='w', pady=3)
        self.download = tk.BooleanVar(value=True)
        ttk.Checkbutton(form, text='不足しているモデルを自動ダウンロードする', variable=self.download).grid(
            row=6, column=0, columnspan=3, sticky='w', pady=6)
        actions = ttk.Frame(form)
        actions.grid(row=7, column=0, columnspan=3, sticky='ew', pady=12)
        self.start_button = ttk.Button(actions, text='吹き替えを開始', style='Accent.TButton', command=self.start, state='disabled')
        self.start_button.pack(side='left')
        self.cancel_button = ttk.Button(actions, text='中止', command=self.cancel, state='disabled')
        self.cancel_button.pack(side='left', padx=8)
        ttk.Button(actions, text='完成動画を開く', command=self.open_result).pack(side='right')
        self.progress = ttk.Progressbar(form, maximum=1)
        self.progress.grid(row=8, column=0, columnspan=3, sticky='ew', pady=8)
        self.status = tk.StringVar(value='処理サーバーを起動しています…')
        ttk.Label(form, textvariable=self.status, wraplength=700).grid(row=9, column=0, columnspan=3, sticky='w')
        self.details = tk.StringVar()
        ttk.Label(form, textvariable=self.details, wraplength=700).grid(row=10, column=0, columnspan=3, sticky='w', pady=8)
        self.tree = ttk.Treeview(library, columns=('title', 'state'), show='headings')
        self.tree.heading('title', text='タイトル')
        self.tree.heading('state', text='状態')
        self.tree.column('title', width=490)
        self.tree.column('state', width=110)
        self.tree.pack(fill='both', expand=True)
        self.tree.bind('<Double-1>', lambda event: self.open_library_item())
        buttons = ttk.Frame(library)
        buttons.pack(fill='x', pady=10)
        ttk.Button(buttons, text='開く', command=self.open_library_item).pack(side='left')
        ttk.Button(buttons, text='更新', command=self.refresh_library).pack(side='left', padx=8)
        ttk.Button(buttons, text='保存フォルダーを追加…', command=self.add_library).pack(side='left')
        ttk.Button(body, text='ログを開く', command=lambda: self.open_path(self.backend.data / 'windows-backend.log')).pack(anchor='e', pady=(8, 0))
        self.submit(self.backend.start, self.started)
        window.after(80, self.drain_events)

    def submit(self, work, done, *, failed=None):
        def finished(future):
            try:
                result = future.result()
            except Exception as exc:
                self.events.put((failed or self.show_error, exc))
            else:
                self.events.put((done, result))
        self.executor.submit(work).add_done_callback(finished)

    def drain_events(self):
        if self.closed:
            return
        while True:
            try:
                callback, result = self.events.get_nowait()
            except queue.Empty:
                break
            callback(result)
        if not self.closed:
            self.window.after(80, self.drain_events)

    def show_error(self, error):
        from tkinter import messagebox
        messagebox.showerror('TransiroYT', str(error), parent=self.window)

    def started(self, _):
        self.ready = True
        self.status.set('動画、またはYouTube URLと保存先を指定してください。')
        self.start_button.configure(state='normal')
        self.refresh_library()
        self.poll()

    def pick_video(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(parent=self.window, filetypes=[('動画', '*.mp4 *.mov *.mkv *.webm *.m4v'), ('すべて', '*.*')])
        if path:
            self.video.set(path)
            self.source.set('file')
            if not self.output.get():
                self.output.set(str(Path(path).with_name(Path(path).stem + '.ja.mp4')))

    def pick_subtitles(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(parent=self.window, filetypes=[('SRT字幕', '*.srt'), ('すべて', '*.*')])
        if path:
            self.subtitles.set(path)

    def pick_output(self):
        from tkinter import filedialog
        path = filedialog.asksaveasfilename(parent=self.window, defaultextension='.mp4', filetypes=[('MP4動画', '*.mp4')])
        if path:
            self.output.set(path)

    def start(self):
        from tkinter import messagebox
        try:
            body = {'output': self.output.get().strip(), 'language': self.language.get().strip(),
                    'speakers': int(self.speakers.get()) if self.speakers.get().strip() else None,
                    'steps': int(self.steps.get()), 'original_volume': float(self.original.get()),
                    'dub_volume': float(self.volume.get()), 'allow_download': self.download.get(),
                    'youtube_quality': self.quality.get()}
            if not body['output']:
                raise ValueError('保存先を指定してください。')
            if self.source.get() == 'file':
                body.update(video=self.video.get().strip(), subtitles=self.subtitles.get().strip() or None)
            else:
                body['youtube_url'] = self.youtube.get().strip()
            if Path(body['output']).exists():
                if not messagebox.askyesno('上書きの確認', '保存先にファイルがあります。上書きしますか？', parent=self.window):
                    return
                body['overwrite'] = True
        except ValueError as exc:
            self.show_error(exc)
            return
        self.start_button.configure(state='disabled')
        def failed(error):
            self.start_button.configure(state='normal')
            self.show_error(error)
        self.submit(lambda: self.backend.request('POST', '/api/file-dubbing', body), self.update_job, failed=failed)

    def cancel(self):
        if self.job and self.job['state'] == 'running':
            job_id = self.job['id']
            self.cancel_button.configure(state='disabled')
            self.submit(lambda: self.backend.request('DELETE', '/api/file-dubbing/' + job_id), self.update_job)

    def update_job(self, result):
        previous = self.job['state'] if self.job else None
        self.job = result['job']
        if not self.job:
            return
        running = self.job['state'] == 'running'
        self.start_button.configure(state='disabled' if running else 'normal')
        self.cancel_button.configure(state='normal' if running else 'disabled')
        self.progress['value'] = self.job['fraction']
        self.status.set(self.job.get('error') or self.job['message'])
        details = [item['message'] for item in self.job['activities'].values() if item.get('message')]
        for item in self.job['downloads'].values():
            total = item.get('total')
            downloaded = item.get('downloaded', 0)
            details.append(f"{item['resource']}: {downloaded / total:.0%}" if total else f"{item['resource']}: {item['state']}")
        self.details.set('\n'.join(details[-7:]))
        if self.job['state'] == 'done' and previous != 'done':
            self.refresh_library()

    def poll(self):
        if self.closed or not self.ready:
            return
        def complete(result):
            self.update_job(result)
            self.window.after(1000, self.poll)
        def failed(error):
            self.status.set(str(error))
            self.window.after(3000, self.poll)
        self.submit(lambda: self.backend.request('GET', '/api/file-dubbing', timeout=5), complete, failed=failed)

    def refresh_library(self, directory=None):
        if not self.ready:
            return
        def display(result):
            self.library_entries = result['entries']
            self.tree.delete(*self.tree.get_children())
            for index, item in enumerate(self.library_entries):
                self.tree.insert('', 'end', iid=str(index), values=(item['title'], '再生できます' if item['available'] else 'ファイルが見つかりません'))
        self.submit(lambda: self.backend.library(directory), display)

    def add_library(self):
        from tkinter import filedialog
        directory = filedialog.askdirectory(parent=self.window)
        if directory:
            self.refresh_library(directory)

    def open_library_item(self):
        selection = self.tree.selection()
        if selection:
            self.open_path(self.library_entries[int(selection[0])]['output'])

    def open_result(self):
        if self.job and self.job['state'] == 'done':
            self.open_path(self.job['output'])

    def open_path(self, path):
        path = Path(path)
        if not path.exists():
            self.show_error(ServiceError('ファイルが見つかりません。'))
            return
        if sys.platform == 'win32':
            os.startfile(str(path))
        else:
            subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', str(path)])

    def open_settings(self):
        if self.ready:
            self.submit(lambda: self.backend.request('GET', '/api/task-routing'), lambda config: SettingsDialog(self, config))

    def close(self):
        from tkinter import messagebox
        if self.job and self.job['state'] == 'running':
            if not messagebox.askyesno('終了の確認', '実行中の吹き替えを中止して終了しますか？', parent=self.window):
                return
        self.closed = True
        self.window.withdraw()
        self.backend.stopping.set()
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.backend.close()
        self.window.destroy()


class SettingsDialog:
    """Edit API connections and explicit per-task fallback order without JSON."""
    labels = {'plamo': 'PLaMo 2B（このPC）', 'gemma': 'Gemma（このPC）',
              'google': 'Google翻訳', 'bing': 'Bing翻訳', 'sarashina': 'Sarashina翻訳'}

    def __init__(self, app, config):
        tk, ttk = app.tk, app.ttk
        self.app, self.config = app, copy.deepcopy(config)
        self.config['enabled'] = True
        if not config['enabled']:
            apis = [f"api:{p['id']}" for p in config['presets'] if p['enabled']]
            for task in ('language', 'translation', 'shortening'):
                order = ['plamo', *apis, 'sarashina', 'google', 'bing', 'gemma'] if task == 'translation' else [*apis, 'gemma']
                self.config[task]['chain'] = [p for p in order if p.startswith('api:') or config['engines'][p]]
        self.window = tk.Toplevel(app.window)
        self.window.title('設定 — TransiroYT')
        self.window.geometry('780x650')
        self.window.transient(app.window)
        self.window.grab_set()
        notebook = ttk.Notebook(self.window)
        notebook.pack(fill='both', expand=True, padx=14, pady=14)
        self.route_lists = {}
        for task, title in [('translation', '翻訳'), ('language', '字幕の言語判定'), ('shortening', '訳文の短縮')]:
            pane = ttk.Frame(notebook, padding=12)
            notebook.add(pane, text=title)
            ttk.Label(pane, text='上から順に試します。短縮は空欄にもできます。').pack(anchor='w')
            choices = tk.Listbox(pane, exportselection=False)
            choices.pack(fill='both', expand=True, pady=10)
            self.route_lists[task] = choices
            buttons = ttk.Frame(pane)
            buttons.pack(fill='x')
            for text, action in [('追加…', lambda t=task: self.add_route(t)), ('削除', lambda t=task: self.remove_route(t)),
                                 ('上へ', lambda t=task: self.move_route(t, -1)), ('下へ', lambda t=task: self.move_route(t, 1))]:
                ttk.Button(buttons, text=text, command=action).pack(side='left', padx=3)
        api = ttk.Frame(notebook, padding=12)
        notebook.add(api, text='AIサービス')
        self.preset_list = tk.Listbox(api, height=5, exportselection=False)
        self.preset_list.pack(fill='x')
        self.preset_list.bind('<<ListboxSelect>>', self.select_preset)
        buttons = ttk.Frame(api)
        buttons.pack(fill='x', pady=6)
        ttk.Button(buttons, text='追加', command=self.add_preset).pack(side='left')
        ttk.Button(buttons, text='削除', command=self.delete_preset).pack(side='left', padx=6)
        fields = ttk.Frame(api)
        fields.pack(fill='x')
        fields.columnconfigure(1, weight=1)
        self.fields = {}
        for row, (name, title) in enumerate([('name', '名前'), ('protocol', 'API形式'), ('base_url', 'ベースURL'), ('model', 'モデルID'), ('api_key', 'APIキー')]):
            variable = tk.StringVar()
            self.fields[name] = variable
            ttk.Label(fields, text=title).grid(row=row, column=0, sticky='w', pady=6, padx=(0, 10))
            widget = (ttk.Combobox(fields, textvariable=variable, values=['chat', 'responses', 'anthropic', 'gemini'], state='readonly')
                      if name == 'protocol' else ttk.Entry(fields, textvariable=variable, show='●' if name == 'api_key' else ''))
            widget.grid(row=row, column=1, sticky='ew', pady=6)
        self.key_status = tk.StringVar()
        ttk.Label(api, textvariable=self.key_status).pack(anchor='w', pady=4)
        self.delete_key = tk.BooleanVar(value=False)
        ttk.Checkbutton(api, text='保存済みAPIキーを削除', variable=self.delete_key).pack(anchor='w')
        buttons = ttk.Frame(api)
        buttons.pack(fill='x', pady=8)
        ttk.Button(buttons, text='接続の変更を反映', command=self.apply_preset).pack(side='left')
        ttk.Button(buttons, text='接続テスト', command=self.test_preset).pack(side='left', padx=6)
        ttk.Label(api, text='APIキーは空欄で保存済みの値を保持します。接続を反映してから各作業に追加してください。', wraplength=690).pack(anchor='w', pady=6)
        sarashina = ttk.Frame(notebook, padding=12)
        notebook.add(sarashina, text='Sarashina')
        ttk.Label(sarashina, text='英語から日本語への翻訳APIです。翻訳の使用先に追加して使います。', wraplength=680).pack(anchor='w', pady=10)
        self.sarashina_key = tk.StringVar()
        self.sarashina_status = tk.StringVar(value='保存状態を確認しています…')
        ttk.Label(sarashina, text='APIキー').pack(anchor='w')
        ttk.Entry(sarashina, textvariable=self.sarashina_key, show='●').pack(fill='x', pady=8)
        ttk.Label(sarashina, textvariable=self.sarashina_status).pack(anchor='w')
        self.sarashina_delete = tk.BooleanVar(value=False)
        ttk.Checkbutton(sarashina, text='保存済みAPIキーを削除', variable=self.sarashina_delete).pack(anchor='w', pady=10)
        ttk.Label(sarashina, text='空欄で保存済みのキーを保持します。').pack(anchor='w')
        app.submit(lambda: app.backend.request('GET', '/api/sarashina-translation'),
                   lambda result: self.sarashina_status.set('APIキー: 保存済み' if result['has_key'] else 'APIキー: 未設定'))
        footer = ttk.Frame(self.window, padding=14)
        footer.pack(fill='x')
        ttk.Button(footer, text='キャンセル', command=self.window.destroy).pack(side='right')
        ttk.Button(footer, text='保存', command=self.save, style='Accent.TButton').pack(side='right', padx=8)
        self.selected_preset = None
        self.refresh()

    def label(self, provider):
        return next((p['name'] for p in self.config['presets'] if provider == 'api:' + p['id']), self.labels.get(provider, provider))

    def refresh(self):
        for task, choices in self.route_lists.items():
            choices.delete(0, 'end')
            for provider in self.config[task]['chain']:
                choices.insert('end', self.label(provider))
        self.preset_list.delete(0, 'end')
        for preset in self.config['presets']:
            self.preset_list.insert('end', preset['name'])

    def add_route(self, task):
        from tkinter import simpledialog
        allowed = ['gemma', *(['plamo', 'google', 'bing', 'sarashina'] if task == 'translation' else []),
                   *(f"api:{p['id']}" for p in self.config['presets'] if p['model'].strip())]
        available = [p for p in allowed if p not in self.config[task]['chain']]
        if not available:
            return
        prompt = '\n'.join(f'{i + 1}. {self.label(provider)}' for i, provider in enumerate(available))
        choice = simpledialog.askinteger('使用先を追加', prompt, minvalue=1, maxvalue=len(available), parent=self.window)
        if choice:
            self.config[task]['chain'].append(available[choice - 1])
            self.refresh()

    def remove_route(self, task):
        selection = self.route_lists[task].curselection()
        if selection:
            self.config[task]['chain'].pop(selection[0])
            self.refresh()

    def move_route(self, task, offset):
        selection = self.route_lists[task].curselection()
        if selection:
            index = selection[0]
            target = index + offset
            chain = self.config[task]['chain']
            if 0 <= target < len(chain):
                chain[index], chain[target] = chain[target], chain[index]
                self.refresh()
                self.route_lists[task].selection_set(target)

    def select_preset(self, _=None):
        selection = self.preset_list.curselection()
        if not selection:
            return
        self.selected_preset = selection[0]
        preset = self.config['presets'][self.selected_preset]
        for name, variable in self.fields.items():
            variable.set('' if name == 'api_key' else preset[name])
        self.delete_key.set(False)
        self.key_status.set('APIキー: 保存済み' if preset.get('has_key') else 'APIキー: 未設定')

    def add_preset(self):
        self.config['presets'].append({'id': uuid.uuid4().hex, 'name': '新しいAPI', 'protocol': 'chat',
                                       'base_url': 'https://api.openai.com/v1', 'model': '', 'enabled': False})
        self.refresh()
        self.preset_list.selection_set(len(self.config['presets']) - 1)
        self.select_preset()

    def apply_preset(self):
        if self.selected_preset is None:
            return
        preset = self.config['presets'][self.selected_preset]
        preset.update({name: var.get().strip() for name, var in self.fields.items() if name != 'api_key'})
        key = self.fields['api_key'].get().strip()
        if key or self.delete_key.get():
            preset['api_key'] = '' if self.delete_key.get() else key
        self.refresh()
        self.preset_list.selection_set(self.selected_preset)

    def delete_preset(self):
        if self.selected_preset is None:
            return
        preset = self.config['presets'].pop(self.selected_preset)
        for task in self.route_lists:
            self.config[task]['chain'] = [p for p in self.config[task]['chain'] if p != 'api:' + preset['id']]
        self.selected_preset = None
        for field in self.fields.values():
            field.set('')
        self.refresh()

    def test_preset(self):
        from tkinter import messagebox
        self.apply_preset()
        if self.selected_preset is None:
            return
        payload = copy.deepcopy(self.config['presets'][self.selected_preset])
        payload.pop('has_key', None)
        self.app.submit(lambda: self.app.backend.request('POST', '/api/task-routing/presets/test', payload),
                        lambda result: messagebox.showinfo('接続テスト', result['message'], parent=self.window))

    def save(self):
        self.apply_preset()
        payload = copy.deepcopy(self.config)
        for preset in payload['presets']:
            preset.pop('has_key', None)
        key = self.sarashina_key.get().strip()
        delete_key = self.sarashina_delete.get()
        def persist():
            if key or delete_key:
                self.app.backend.request('PUT', '/api/sarashina-translation', {'api_key': '' if delete_key else key})
            return self.app.backend.request('PUT', '/api/task-routing', payload)
        self.app.submit(persist, lambda _: self.window.destroy())


def configure_tk(root):
    # Standalone Python's compiled Tcl paths may refer to its build machine.
    for base in (root / 'runtime/python', Path(sys.base_prefix)):
        for folder in ('tcl', 'lib'):
            for key, name in (('TCL_LIBRARY', 'tcl8.6'), ('TK_LIBRARY', 'tk8.6')):
                library = base / folder / name
                if library.is_dir():
                    os.environ.setdefault(key, str(library))


def main():
    import tkinter as tk
    root = Path(os.environ.get('TRANSIROYT_RESOURCE_ROOT', Path(__file__).resolve().parents[1]))
    configure_tk(root)
    window = tk.Tk()
    app = Desktop(window, Backend(root))
    try:
        window.mainloop()
    finally:
        app.closed = True
        app.backend.stopping.set()
        app.executor.shutdown(wait=True, cancel_futures=True)
        app.backend.close()
