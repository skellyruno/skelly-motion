"""Reusable local R23 project. One trusted setup, one click for subsequent films."""
from pathlib import Path
import argparse,json,subprocess,sys,os,signal,queue,threading
from studio_product_performance_campaign import renderer_manifest

KEYS={'version','base','renderer_manifest','cache','output_dir','stem','quality'}
def load_project(path):
    p=Path(path).resolve();r=json.loads(p.read_text())
    if not isinstance(r,dict) or set(r)!=KEYS or type(r['version'])!=int or r['version']!=1 or r['quality'] not in ('hd','preview'):raise ValueError('invalid audible project')
    for k in ('base','renderer_manifest','cache','output_dir','stem'):
        if not isinstance(r[k],str) or (k!='stem' and not r[k].strip()):raise ValueError('missing project input '+k)
        if r[k]:r[k]=str((p.parent/r[k]).resolve())
    for k in ('base','renderer_manifest'):
        if not Path(r[k]).is_file():raise ValueError('missing '+k)
    if r['stem'] and not Path(r['stem']).is_file():raise ValueError('missing aligned stem')
    renderer_manifest(r['renderer_manifest'])
    if not Path(r['output_dir']).is_dir():raise ValueError('output folder missing')
    return r

def command(path,new_song=None):
    r=load_project(path);directory=Path(r['output_dir']);out=next((directory/f'Skelliere-Audible-{i:03d}.mp4' for i in range(1,10000) if not (directory/f'Skelliere-Audible-{i:03d}.mp4').exists() and not (directory/f'Skelliere-Audible-{i:03d}.mp4.json').exists()),None)
    if out is None:raise ValueError('no unused output name')
    cmd=[sys.executable,str(Path(__file__).with_name('studio_product_audible.py')),r['base'],r['renderer_manifest'],r['cache'],str(out),'--quality',r['quality']]
    if new_song:
        song=Path(new_song).resolve()
        if not song.is_file():raise ValueError('new song missing')
        cmd+=['--song',str(song),'--assets',str(Path(r['base']).parent)]
    elif r['stem']:cmd+=['--stem',r['stem']]
    return cmd,out

def launch(path=None,run_loop=True):
    import tkinter as tk
    from tkinter import ttk,filedialog,messagebox
    root=tk.Tk();root.title('Skell Motion | Audible Performance');root.geometry('840x560');root.minsize(650,480);root.configure(bg='#141816')
    style=ttk.Style(root);style.theme_use('clam');style.configure('.',background='#141816',foreground='#e9e5d6',fieldbackground='#263129');style.configure('TEntry',foreground='#e9e5d6',fieldbackground='#263129');style.configure('TButton',background='#34443a',foreground='#e9e5d6',padding=10);style.configure('Accent.TButton',background='#c0ed72',foreground='#141816');style.map('TButton',background=[('disabled','#263129'),('active','#536849')]);style.configure('Horizontal.TProgressbar',background='#c0ed72',troughcolor='#263129')
    body=ttk.Frame(root,padding=24);body.pack(fill='both',expand=True);body.columnconfigure(0,weight=1);body.rowconfigure(6,weight=1)
    ttk.Label(body,text='PRODUCT STUDIO',font=('Sans',26,'bold')).grid(row=0,column=0,sticky='w');ttk.Label(body,text='AUDIBLE PERFORMANCE  /  RECORD · PROCESS · DIRECT',foreground='#c0ed72').grid(row=1,column=0,sticky='w',pady=(0,16))
    project=tk.StringVar(value=str(path or ''));new_song=tk.StringVar(value='');status=tk.StringVar(value='Open a saved local production project.');summary=tk.StringVar(value='No project loaded.');row=ttk.Frame(body);row.grid(row=2,column=0,sticky='ew');row.columnconfigure(0,weight=1);ttk.Entry(row,textvariable=project).grid(row=0,column=0,sticky='ew');
    def inspect():
        try:
            r=load_project(project.get());summary.set(f"{Path(new_song.get() or r['base']).name}\n{('Aligned stem: '+Path(r['stem']).name) if r['stem'] and not new_song.get() else 'Estimated harmonic layer — not isolated vocals'}\nSlow reverb and delay gestures · {r['quality'].upper()} · Reuse verified takes");status.set('Ready. Native renderer verified.');go.configure(state='normal')
        except Exception as e:summary.set(str(e));go.configure(state='disabled')
    def choose():
        q=filedialog.askopenfilename(filetypes=[('Audible project','*.json')]);
        if q:project.set(q);new_song.set('');inspect()
    def choose_song():
        q=filedialog.askopenfilename(filetypes=[('Audio','*.mp3 *.wav *.flac *.m4a')]);
        if q:new_song.set(q);inspect()
    ttk.Button(row,text='Open project',command=choose).grid(row=0,column=1,padx=(10,0));ttk.Button(row,text='New song',command=choose_song).grid(row=0,column=2,padx=(8,0));ttk.Label(body,textvariable=summary,wraplength=760).grid(row=3,column=0,sticky='w',pady=14)
    bar=ttk.Progressbar(body,mode='indeterminate');bar.grid(row=5,column=0,sticky='ew',pady=8);log=tk.Text(body,bg='#0e130f',fg='#c0cfbf',font=('Monospace',10),relief='flat',height=8);log.grid(row=6,column=0,sticky='nsew');ttk.Label(body,textvariable=status,wraplength=760).grid(row=7,column=0,sticky='w',pady=8)
    actions=ttk.Frame(body);actions.grid(row=4,column=0,sticky='w');messages=queue.Queue();proc=None;output=None
    def start():
        nonlocal proc,output
        if proc is not None:return
        try:
            cmd,output=command(project.get(),new_song.get() or None);proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,start_new_session=os.name!='nt');p=proc;go.configure(state='disabled');stop.configure(state='normal');bar.start(12);status.set('Recording and rendering locally…')
            def read():
                for line in p.stdout:messages.put(('line',line))
                messages.put(('done',p.wait()))
            threading.Thread(target=read,daemon=True).start()
        except Exception as e:messagebox.showerror('Cannot start',str(e))
    def cancel():
        if proc and proc.poll() is None:
            if os.name=='nt':subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True)
            else:os.killpg(proc.pid,signal.SIGTERM)
            status.set('Stopping; existing verified captures preserved.')
    def poll():
        nonlocal proc
        try:
            while True:
                kind,v=messages.get_nowait()
                if kind=='line':log.insert('end',v);log.see('end')
                else:
                    proc=None;bar.stop();go.configure(state='normal');stop.configure(state='disabled');status.set(f'Exported: {output}' if v==0 and output.is_file() else 'Stopped or failed. Review log; previous evidence preserved.')
        except queue.Empty:pass
        root.after(100,poll)
    go=ttk.Button(actions,text='CREATE AUDIBLE FILM',style='Accent.TButton',state='disabled',command=start);go.pack(side='left');stop=ttk.Button(actions,text='Cancel',state='disabled',command=cancel);stop.pack(side='left',padx=12)
    def close():
        if proc is not None:cancel();return
        root.destroy()
    root.protocol('WM_DELETE_WINDOW',close);root.after(100,poll)
    if path:inspect()
    if run_loop:root.mainloop()
    return root

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',nargs='?');p.add_argument('--gui',action='store_true');p.add_argument('--song');a=p.parse_args()
    if a.gui or not a.project:launch(a.project)
    else:
        cmd,out=command(a.project,a.song);subprocess.run(cmd,check=True);print(out)
