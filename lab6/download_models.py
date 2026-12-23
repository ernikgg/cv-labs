"""Загрузка официальных весов Depth Anything V2 Small (Transformers)."""
import json
from pathlib import Path
from urllib.request import Request, urlopen

CHECKPOINTS = Path(__file__).resolve().parent / 'checkpoints'
MODELS = {'relative': 'depth-anything/Depth-Anything-V2-Small-hf',
          'metric': 'depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf'}


def download():
    for kind, model in MODELS.items():
        directory = CHECKPOINTS / kind
        directory.mkdir(parents=True, exist_ok=True)
        for name in ('config.json', 'preprocessor_config.json', 'model.safetensors'):
            path = directory / name
            if path.exists() and (name.endswith('.json') or path.stat().st_size > 90_000_000):
                continue
            pending = path.with_suffix(path.suffix + '.part')
            request = Request(f'https://huggingface.co/{model}/resolve/main/{name}?download=true',
                              headers={'User-Agent': 'Depth-Anything-V2-lab'})
            print(f'Загрузка {model}/{name}', flush=True)
            with urlopen(request, timeout=90) as response, pending.open('wb') as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
            if name.endswith('.json'):
                json.loads(pending.read_text(encoding='utf-8'))
            elif pending.stat().st_size < 90_000_000:
                raise RuntimeError(f'Неполный файл весов: {pending}')
            pending.replace(path)


if __name__ == '__main__':
    download()
