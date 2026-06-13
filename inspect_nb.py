import json, re
path = 'testing.ipynb'
with open(path, 'r', encoding='utf-8') as f:
    nb = json.load(f)
for i, cell in enumerate(nb.get('cells', [])):
    if cell.get('cell_type') != 'code':
        continue
    src = ''.join(cell.get('source', []))
    if re.search(r'streamlit|import streamlit|predict_image|model.predict|load_model|def predict', src, re.I):
        print('CELL', i)
        print(src)
        print('---')
