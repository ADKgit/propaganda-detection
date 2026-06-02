import json
with open('propaganda_detection - Copy.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)
    
for i, cell in enumerate(nb['cells']):
    source = ''.join(cell.get('source', []))
    if 'Create BIO tokens' in source:
        print(f'Cell index: {i}')
        print(f'Cell type: {cell.get("cell_type")}')
        print(f'Cell id: {cell.get("id")}')
        break
