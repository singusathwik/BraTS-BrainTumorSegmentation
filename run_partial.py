import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

NB_IN = 'brain_tumor.ipynb'
NB_OUT = 'brain_tumor_partial_executed.ipynb'

nb = nbformat.read(NB_IN, as_version=4)

# find index of the training cell (contains 'model.fit' or 'Train model')
stop_idx = len(nb.cells)
for i, cell in enumerate(nb.cells):
    if cell.get('cell_type') == 'code' and 'model.fit' in ''.join(cell.get('source', '')):
        stop_idx = i
        break

trimmed = nbformat.v4.new_notebook()
trimmed.cells = nb.cells[:stop_idx]

client = NotebookClient(trimmed, timeout=600, kernel_name='python3')
print(f'Executing {len(trimmed.cells)} cells (up to training cell index {stop_idx})...')
try:
    client.execute()
    nbformat.write(trimmed, NB_OUT)
    print('Partial execution completed. Saved to', NB_OUT)
except CellExecutionError as e:
    print('Execution error:', e)
    nbformat.write(trimmed, NB_OUT)
    print('Partial notebook saved (with errors) to', NB_OUT)
