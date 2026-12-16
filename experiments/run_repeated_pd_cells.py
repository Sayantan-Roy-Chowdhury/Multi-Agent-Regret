"""Execute notebook 13's VS Code cells and refresh its captured outputs.

Run from the repository root:
    .venv/bin/python experiments/run_repeated_pd_cells.py
One CPU core/thread is enforced by the experiment's first cell. Existing observed
output comment cells are replaced, never reinterpreted as results of a new run.
All scientific computations rerun; no hidden caches or external services.
"""
from pathlib import Path
import base64
import contextlib
import io
import json
import traceback


def main():
    path=Path(__file__).resolve().with_name('13_repeated_pd_geometry.py')
    cells=[];rendered=[];scope={'__file__':str(path),'__name__':'__main__'}
    for part in path.read_text().split('# %%'):
        if not part.strip():continue
        if part.startswith(' [markdown]'):
            source='\n'.join(line[2:] if line.startswith('# ') else '' if line=='#' else line for line in part.splitlines()[1:]).strip()+'\n'
            if source.startswith('**Observed output from the recorded run:**'):continue
            cells.append(dict(cell_type='markdown',metadata={},source=source.splitlines(True)))
            rendered.append('# %%'+part)
            continue
        source=part.lstrip('\n');capture=io.StringIO()
        count=sum(c['cell_type']=='code' for c in cells)+1
        print(f'Running code cell {count}',flush=True)
        try:
            with contextlib.redirect_stdout(capture):exec(compile(source,str(path),'exec'),scope)
        except Exception:
            print(capture.getvalue(),flush=True)
            traceback.print_exc()
            raise
        output=capture.getvalue();print(output,flush=True)
        outputs=[dict(output_type='stream',name='stdout',text=output.splitlines(True))]
        if 'Saved figures/training.png and figures/geometry.png' in output:
            for name in ['training','geometry']:
                figure=path.parent/'results'/'13_repeated_pd_geometry'/'figures'/f'{name}.png'
                outputs.append(dict(output_type='display_data',data={'image/png':base64.b64encode(figure.read_bytes()).decode(),'text/plain':[f'{name}.png']},metadata={}))
        cells.append(dict(cell_type='code',execution_count=count,metadata={},source=source.splitlines(True),outputs=outputs))
        rendered.append('# %%\n'+source.rstrip()+'\n\n# %% [markdown]\n# **Observed output from the recorded run:**\n# ```text\n'+''.join('# '+line+'\n' for line in output.rstrip().splitlines())+'# ```\n\n')
    for i,cell in enumerate(cells):cell['id']=f'repeated-pd-{i:02d}'
    notebook=dict(cells=cells,metadata={'kernelspec':{'display_name':'Python (.venv)','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.13.9'}},nbformat=4,nbformat_minor=5)
    path.with_suffix('.ipynb').write_text(json.dumps(notebook,indent=1))
    path.write_text(''.join(rendered))
    print(f'Refreshed {path.name} and its executed notebook.',flush=True)


if __name__=='__main__':main()
