### Run recursive_nmf.ipynb without opening it:  python run_recursive.py SUBJECT COMPONENT MAIN_RUN
### e.g.  python run_recursive.py 1 utensil whole_brain      (results go to results_recursive/)
import sys
import nbformat
from nbclient import NotebookClient
subj, comp, run = int(sys.argv[1]), sys.argv[2], sys.argv[3]
nb = nbformat.read('recursive_nmf.ipynb', as_version=4)
for c in nb.cells:
    if c.cell_type == 'code' and "MAIN_RUN = 'ventral'" in c.source:
        c.source = (c.source.replace("SUBJECT = 1 ", "SUBJECT = %d " % subj)
                    .replace("COMPONENT = 'food' ", "COMPONENT = '%s' " % comp)
                    .replace("MAIN_RUN = 'ventral' ", "MAIN_RUN = '%s' " % run))
NotebookClient(nb, timeout=3000, kernel_name='python3', resources={'metadata': {'path': '.'}}).execute()
print('done: subject %d, %s, %s' % (subj, comp, run))
