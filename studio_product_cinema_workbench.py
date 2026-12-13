"""Compact local capture-to-film front end for the R21 native performance director.
No downloads, no untrusted executable discovery, no shell interpolation.
"""
from __future__ import annotations
import json, os, re, subprocess, sys, threading, queue, signal
from pathlib import Path


def build_command(assets,source,output,recording,mode='reuse',quality='hd',proof=True):
    if any(not str(v).strip() for v in (assets,source,output,recording)):raise ValueError('Select all four paths.')
    assets,source,output,recording=(Path(v).expanduser().resolve() for v in (assets,source,output,recording))
    if not assets.is_dir() or not source.is_file() or not output.parent.is_dir() or output.suffix.lower()!='.mp4':raise ValueError('Select an asset directory, existing source movie and new MP4 output.')
    if output.exists():raise FileExistsError(output)
    if quality not in ('hd','preview'):raise ValueError('Unknown output quality.')
    cmd=[sys.executable,str(Path(__file__).with_name('studio_product_cinema.py')),str(assets),str(source),str(output),'--format',quality]
    if mode=='reuse':
        if not recording.is_dir() or not (recording/'performance-provenance.json').is_file():raise ValueError('Select a sealed native performance folder.')
        cmd+=['--interaction',str(recording)]
    elif mode=='capture':
        if not recording.is_file() or recording.stat().st_size>65536:raise ValueError('Select a trusted renderer manifest JSON.')
        data=json.loads(recording.read_text())
        if not isinstance(data,dict) or set(data)!={'renderer','sha256','source_commit'} or any(not isinstance(v,str) for v in data.values()) or not re.fullmatch('[a-f0-9]{64}',data['sha256']) or not re.fullmatch('[a-f0-9]{40}',data['source_commit']):raise ValueError('Renderer manifest must pin the executable, SHA256 and exact commit.')
        renderer=(recording.parent/data['renderer']).resolve()
        if not renderer.is_file():raise ValueError('Pinned renderer not found.')
        take=output.with_name(output.stem+'-native-capture')
        if take.exists():raise FileExistsError(take)
        cmd+=['--renderer',str(renderer),'--renderer-sha256',data['sha256'],'--source-commit',data['source_commit'],'--capture-output',str(take)]
    else:raise ValueError('Unknown recording mode.')
    if proof:
        p=output.with_name(output.stem+'-DSP-AB.mp4')
        if p.exists():raise FileExistsError(p)
        cmd+=['--proof',str(p)]
    return cmd


def launch(initial=None,run_loop=True):
    import tkinter as tk
    from tkinter import ttk,filedialog,messagebox
    root=tk.Tk();root.title('Skell Motion / Product Studio');root.geometry('900x590');root.minsize(740,530);root.configure(bg='#131916')
    style=ttk.Style(root);style.theme_use('clam');style.configure('.',background='#131916',foreground='#e9e5d6',fieldbackground='#243129');style.configure('TEntry',fieldbackground='#243129',foreground='#e9e5d6',insertcolor='#e9e5d6');style.configure('TButton',background='#26382d',foreground='#e9e5d6',padding=7);style.map('TButton',background=[('active','#395a43'),('disabled','#1d2721')],foreground=[('disabled','#818b81')]);style.configure('Accent.TButton',background='#a6d26a',foreground='#131916');style.map('Accent.TButton',background=[('active','#c0ed72'),('disabled','#53684c')]);style.configure('TLabel',background='#131916',foreground='#e9e5d6');style.configure('Horizontal.TProgressbar',background='#c0ed72',troughcolor='#243129')
    body=ttk.Frame(root,padding=24);body.pack(fill='both',expand=True);body.columnconfigure(1,weight=1)
    ttk.Label(body,text='PRODUCT STUDIO',font=('Sans',25,'bold')).grid(row=0,column=0,columnspan=3,sticky='w')
    ttk.Label(body,text='REAL PERFORMANCE / CAPTURE → DIRECT → EXPORT',foreground='#c0ed72',font=('Sans',10)).grid(row=1,column=0,columnspan=3,sticky='w',pady=(0,16))
    values={k:tk.StringVar(value=(initial or {}).get(k,'')) for k in ('assets','source','recording','output')};mode=tk.StringVar(value='reuse');quality=tk.StringVar(value='hd');proof=tk.BooleanVar(value=True)
    options=ttk.Frame(body);options.grid(row=2,column=0,columnspan=3,sticky='w',pady=(0,9));ttk.Radiobutton(options,text='Reuse verified take',variable=mode,value='reuse').pack(side='left',padx=(0,18));ttk.Radiobutton(options,text='Record new take (trusted renderer manifest)',variable=mode,value='capture').pack(side='left')
    def choose(k):
        if k=='assets' or (k=='recording' and mode.get()=='reuse'):p=filedialog.askdirectory()
        elif k=='output':p=filedialog.asksaveasfilename(defaultextension='.mp4',filetypes=[('MP4 video','*.mp4')])
        elif k=='recording':p=filedialog.askopenfilename(filetypes=[('Trusted renderer manifest','*.json')])
        else:p=filedialog.askopenfilename(filetypes=[('Approved 30s MP4','*.mp4')])
        if p:values[k].set(p)
    for row,(key,title) in enumerate((('assets','Quick4 asset folder'),('source','Approved 30s soundtrack movie'),('recording','Native take / renderer manifest'),('output','New movie file')),3):
        ttk.Label(body,text=title).grid(row=row,column=0,sticky='w',pady=5);ttk.Entry(body,textvariable=values[key]).grid(row=row,column=1,sticky='ew',padx=10,pady=5);ttk.Button(body,text='Browse',command=lambda k=key:choose(k)).grid(row=row,column=2,sticky='e',pady=5)
    opts=ttk.Frame(body);opts.grid(row=7,column=0,columnspan=3,sticky='w',pady=(12,5));ttk.Radiobutton(opts,text='Full HD',variable=quality,value='hd').pack(side='left');ttk.Radiobutton(opts,text='Preview',variable=quality,value='preview').pack(side='left',padx=14);ttk.Checkbutton(opts,text='Export real dry / processed proof',variable=proof).pack(side='left',padx=15)
    progress=ttk.Progressbar(body,maximum=720);progress.grid(row=9,column=0,columnspan=3,sticky='ew',pady=(10,6));status=tk.StringVar(value='Choose your verified assets and performance recording.');ttk.Label(body,textvariable=status,wraplength=810).grid(row=10,column=0,columnspan=3,sticky='w')
    log=tk.Text(body,height=7,bg='#0c110e',fg='#b8cebd',font=('Monospace',10),state='disabled',relief='flat');log.grid(row=11,column=0,columnspan=3,sticky='nsew',pady=(8,0));body.rowconfigure(11,weight=1)
    actions=ttk.Frame(body);actions.grid(row=8,column=0,columnspan=3,sticky='ew');messages=queue.Queue();proc=None
    def add(line):log.configure(state='normal');log.insert('end',line+'\n');log.see('end');log.configure(state='disabled')
    def start():
        nonlocal proc
        if proc is not None:return
        try:
            cmd=build_command(**{k:v.get() for k,v in values.items()},mode=mode.get(),quality=quality.get(),proof=proof.get())
            if mode.get()=='capture' and not messagebox.askyesno('Trusted native renderer','Run the explicitly pinned local renderer from your selected manifest?'):return
            proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=os.name!='nt');running=proc
            go.configure(state='disabled');stop.configure(state='normal');progress.configure(value=0);status.set('Recording or validating source evidence…')
            def reader():
                for line in running.stdout:messages.put(('line',line.rstrip()))
                messages.put(('done',running.wait()))
            threading.Thread(target=reader,daemon=True).start()
        except Exception as exc:messagebox.showerror('Cannot start',str(exc))
    def cancel():
        if proc and proc.poll() is None:
            if os.name!='nt':os.killpg(proc.pid,signal.SIGTERM)
            else:subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],check=False,capture_output=True)
            status.set('Stopping local render…')
    def poll():
        nonlocal proc
        try:
            while True:
                kind,data=messages.get_nowait()
                if kind=='line':
                    add(data);m=re.search(r'Rendering frame (\d+)/720',data)
                    if m:progress.configure(value=int(m.group(1)));status.set('Rendering native performance film…')
                    elif data.startswith('Verified movie:'):status.set('Movie verified; finishing optional proof…')
                else:
                    proc=None;go.configure(state='normal');stop.configure(state='disabled');status.set('Verified export complete.' if data==0 else f'Export stopped or failed ({data}); see log.');progress.configure(value=720 if data==0 else progress['value'])
        except queue.Empty:pass
        root.after(100,poll)
    go=ttk.Button(actions,text='CAPTURE & RENDER FILM',style='Accent.TButton',command=start);go.pack(side='left');stop=ttk.Button(actions,text='Cancel',command=cancel,state='disabled');stop.pack(side='left',padx=12)
    def close():
        if proc is not None and proc.poll() is None:
            if not messagebox.askyesno('Stop export?','Cancel the running local export and close?'):return
            cancel();return
        root.destroy()
    root.protocol('WM_DELETE_WINDOW',close);root.after(100,poll)
    if run_loop:root.mainloop()
    return root
