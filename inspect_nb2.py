import json
path = 'testing.ipynb'
with open(path, 'r', encoding='utf-8') as f:
    nb = json.load(f)
for i, cell in enumerate(nb.get('cells', [])):
    if cell.get('cell_type') != 'code':
        continue
    src = ''.join(cell.get('source', []))
    print('CELL', i, 'len', len(src.splitlines()))
    print(src[:400])
    print('---')
